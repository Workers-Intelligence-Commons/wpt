"""The service as openapi.yaml describes it: every route of the description
is there and answers as it says, those that need a token refuse a caller
without one, what the description does not take is refused, and the
settings the service does not start with."""

import hashlib
import socket

import httpx2
import pytest

from running import LONGEST, TOKEN, Refusal

KEY = "0" * 64


def test_every_route_of_the_description_answers_as_it_says(freight):
    assert freight.ask("GET", "/v1/health", token=None) == {"sandbox": True, "depot": True, "dock": True}
    request = freight.request(read=2)
    key = freight.ask("POST", "/v1/resolve", request)["key"]
    note = freight.deliver(request)
    assert note["key"] == key and freight.ask("GET", "/v1/jobs")[0]["answer"] == note
    held = freight.depot.hold("findCredits")
    job = freight.ask("POST", "/v1/jobs", freight.request())["id"]
    assert held.reached.wait(LONGEST)
    freight.ask("POST", f"/v1/jobs/{job}/cancel")
    held.release.set()
    assert freight.pages("/v1/deliveries", "deliveries") == [freight.ask("GET", f"/v1/deliveries/{key}")]
    assert len(freight.pages(f"/v1/deliveries/{key}/reads", "reads")) == 6
    freight.ask("POST", "/v1/erasure-checks")
    assert freight.answered == set(freight.description.operations)  # ask checked each answer against its schema


def test_the_routes_that_need_a_token_refuse_a_caller_without_one(freight):
    for one in freight.description.operations.values():
        path = one.path.replace("{job}", "none").replace("{key}", KEY)
        for token in (None, "wrong", hashlib.sha256(TOKEN.encode()).hexdigest()):
            said = None
            try:
                freight.ask(one.method, path, token=token)
            except Refusal as refused:
                said = refused.code
            assert (said == "unauthorized") == one.token, one.id
    # a token added or taken away counts at once, and none is ever printed
    freight.tokens.write_text(f"other {hashlib.sha256(b'another').hexdigest()}\n")
    assert freight.ask("GET", "/v1/jobs", token="another") == []
    with pytest.raises(Refusal, match="needs a token"):
        freight.ask("GET", "/v1/jobs")
    assert not [one for one in (TOKEN, "another", freight.dock.TOKEN) if one in freight.said]


def test_what_the_description_does_not_take_is_invalid(freight):
    request = freight.request()
    bodies = [[], {}, {**request, "parts": []}, {**request, "settings": None}, {**request, "snapshot": {}},
              {**request, "snapshot": {"name": "s1", "change": 1}}, {**request, "inputs": {"a": "short"}},
              {**request, "code": {**request["code"], "entry": "walk"}}, {**request, "settings": {"a": "\ud800"}},
              {**request, "code": {**request["code"], "packages": [{"key": "a"}]}}]
    for path in ("/v1/jobs", "/v1/resolve"):
        for body in bodies:
            with pytest.raises(Refusal) as refused:
                freight.ask("POST", path, body)
            assert refused.value.code == "invalid", body
        for content in (b"", b"{", b'{"depot": NaN}', b"[" * 100_000):
            with pytest.raises(Refusal) as refused:
                freight.ask("POST", path, content=content)
            assert refused.value.code == "invalid"
    for path, query in (("/v1/jobs", {"limit": 1001}), ("/v1/jobs/none", {"wait": 61}), ("/v1/jobs", {"limit": "x"}),
                        ("/v1/deliveries", {"limit": 0}), ("/v1/deliveries", {"after": "x"}),
                        (f"/v1/deliveries/{KEY}/reads", {"after": "-1"}), ("/v1/deliveries/short", {})):
        with pytest.raises(Refusal) as refused:
            freight.ask("GET", path, **query)
        assert refused.value.code == "invalid", path
    assert freight.ask("GET", "/v1/jobs") == []


def test_a_request_names_the_depot_this_freight_reads(stopped):
    freight = stopped.start(DEPOT_URL="https://fox.example/")
    keys = {freight.ask("POST", "/v1/resolve", {**freight.request(), "depot": one})["key"]
            for one in (freight.depot.url, "https://fox.example", "fox")}
    assert len(keys) == 1
    with pytest.raises(Refusal, match="this freight reads the depot https://fox.example") as refused:
        freight.ask("POST", "/v1/jobs", {**freight.request(), "depot": "https://elsewhere.example"})
    assert refused.value.code == "refused"


def test_a_path_that_is_no_route_and_bytes_that_are_no_request_are_problems(freight):
    for method, path in (("GET", "/"), ("DELETE", "/v1/jobs"), ("GET", "/v1/jobs/a/b")):
        answer = httpx2.request(method, freight.url + path)
        assert (answer.status_code, answer.json()["code"]) == (404, "not_found")
        assert answer.headers["content-type"] == "application/problem+json"
    host, _, port = freight.url.removeprefix("http://").partition(":")
    with socket.create_connection((host, int(port)), timeout=LONGEST) as line:
        line.sendall(b"nonsense\r\n\r\n")
        assert b'"code": "invalid"' in line.makefile("rb").read()


def test_a_freight_without_a_sandbox_says_so_and_queues_nothing(stopped):
    freight = stopped.start(FREIGHT_SANDBOX="another")
    assert freight.ask("GET", "/v1/health") == {"sandbox": False, "depot": True, "dock": True}
    with pytest.raises(Refusal, match="FREIGHT_SANDBOX") as refused:
        freight.ask("POST", "/v1/jobs", freight.request())
    assert refused.value.code == "unavailable" and freight.ask("GET", "/v1/jobs") == []


@pytest.mark.parametrize("name, value, said", [
    ("DEPOT", "/home/ada/depot.sqlite", "DEPOT names a running depot service by its http:// or https:// address"),
    ("DOCK", "file:///home/ada/dock", "DOCK names a running dock service by its http:// or https:// address"),
    ("DOCK", "s3://bucket/prefix", "set DOCK to its address"),
    ("DEPOT", "", "DEPOT is not set"), ("DOCK_TOKEN", "", "DOCK_TOKEN is not set"),
    ("FREIGHT_TOKENS", "", "FREIGHT_TOKENS is not set"), ("FREIGHT_TOKENS", "none", "cannot be read"),
    ("FREIGHT_HOME", "", "FREIGHT_HOME is not set"), ("FREIGHT_READERS", "two", "FREIGHT_READERS is a whole number"),
    ("FREIGHT_MEMORY", "8G", "FREIGHT_MEMORY is a whole number"),
    ("FREIGHT_RETRY_SECONDS", "-1", "FREIGHT_RETRY_SECONDS is a number of seconds"),
])
def test_the_service_does_not_start_with_a_setting_it_cannot_use_and_says_what_to_set(stopped, name, value, said):
    process = stopped.command("serve", "--port", "0", **{name: value})
    printed, _ = process.communicate(timeout=LONGEST)
    assert process.returncode == 1 and said in printed and "listening" not in printed


@pytest.mark.parametrize("line, mode, said", [("wpt the-token-itself", 0o600, "line 1"),
                                              ("wpt " + "a" * 64, 0o666, "may be written by one")])
def test_a_tokens_file_the_freight_cannot_trust_is_refused_and_never_repeated(stopped, line, mode, said):
    stopped.tokens.write_text(line + "\n")
    stopped.tokens.chmod(mode)
    process = stopped.command("serve", "--port", "0")
    printed, _ = process.communicate(timeout=LONGEST)
    assert process.returncode == 1 and said in printed and line.split()[1] not in printed
