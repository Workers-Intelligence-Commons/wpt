import json
import shutil
import subprocess
import sys

from wpt.chat import main
import pytest
import torch

from depots import Declaration, Depot, NewText
from wpt_inference import COSTS_FILE, costs_file, costs_setup
from wpt_services import dock as dock_api

from wpt_model import (WPT, Drafter, DrafterConfig, DrafterMismatch, ModelConfig, load_drafter, load_model, save_drafter, save_model,
                       tokenizer_identity, weight_hashes)
from wpt_tokenizer import Tokenizer


def model_folder(folder, notice=None):
    tokenizer = Tokenizer.train([b"the quick brown fox jumps over the lazy dog"] * 4, 516)
    config = ModelConfig(vocab_size=tokenizer.vocab_size, block_size=8, window_layers=1,
                         sparse_groups=1, sparse_layers=1, d_model=8, attention_heads=1, attention_head_dim=64,
                         n_experts=2, top_k=1,
                         expert_width=4, latent_width=4, shared_width=8, engram_layers=[1], engram_order=2,
                         engram_heads=1, engram_dim=4, engram_table_size=31, residual_groups=3)
    save_model(WPT(config), folder, tokenizer.to_bytes(), "fox version 1")
    # an untrained drafter, named as trained against these weights: a model folder always holds one
    save_drafter(Drafter(config, DrafterConfig.for_model(config)), folder, *tokenizer_identity(folder),
                 provenance={"target": {"weights": weight_hashes(folder)}})
    if notice is not None:
        (folder / "NOTICE").write_text(notice)
    return folder


def test_the_start_line_names_the_licenses_and_where_the_notice_is(tmp_path, monkeypatch, capsys):
    folder = model_folder(tmp_path / "model", notice="the notice\n")
    monkeypatch.setattr("builtins.input", lambda prompt: "")  # an empty line quits
    main([str(folder)])
    assert (f"generated text: CC0-1.0; weights: AGPL-3.0-or-later; the texts it learned from and their notices: {folder / 'NOTICE'} "
            "(wpt chat --about)") in capsys.readouterr().out


def test_a_folder_whose_drafter_is_missing_or_of_other_weights_is_refused(tmp_path, monkeypatch):
    # a model and its drafter are one unit: no option skips the check
    folder = model_folder(tmp_path / "model")
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    provenance = folder / "drafter" / "provenance.json"
    provenance.write_text('{"target": {"weights": {"model.safetensors": "0"}}}')
    with pytest.raises(SystemExit, match="DrafterMismatch: .*its drafter was trained against weights"):
        main([str(folder)])
    provenance.unlink()
    with pytest.raises(SystemExit, match="DrafterMismatch: .*no drafter"):
        main([str(folder)])


def test_a_folder_saved_without_a_drafter_says_so_and_writes_with_the_model_alone(tmp_path, monkeypatch, capsys):
    # wpt train --no-drafter: the folder's provenance.json says it has none
    folder = model_folder(tmp_path / "model")
    shutil.rmtree(folder / "drafter")
    (folder / "provenance.json").write_text(json.dumps({"options": {"drafter": False}}))
    monkeypatch.setattr("wpt.chat.measure_costs", lambda *args: pytest.fail("no drafter: nothing is scheduled"))
    answers = iter(["the", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    main([str(folder), "--max-new-tokens", "3"])
    out = capsys.readouterr().out
    assert "without a drafter, saved by wpt train --no-drafter: it writes alone, slower" in out and "\nthe" in out
    with pytest.raises(SystemExit, match="--scheduler-costs: .*saved without a drafter"):
        main([str(folder), "--scheduler-costs", "run"])
    with pytest.raises(DrafterMismatch, match="saved without a drafter .*without --no-drafter trains one"):
        load_drafter(folder)


def test_about_prints_the_folder_notice(tmp_path, capsys):
    folder = model_folder(tmp_path / "model", notice="WPT model notice\n\nSources...\n")
    main([str(folder), "--about"])
    assert capsys.readouterr().out == "WPT model notice\n\nSources...\n"


def test_a_folder_without_notice_still_names_the_licenses(tmp_path, monkeypatch, capsys):
    folder = model_folder(tmp_path / "model")
    main([str(folder), "--about"])
    about = capsys.readouterr().out
    assert "AGPL-3.0-or-later" in about and "CC0-1.0" in about and "https://github.com/Workers-Intelligence-Commons/wpt" in about
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    main([str(folder)])
    assert "this folder has no NOTICE; notices: https://github.com/Workers-Intelligence-Commons/wpt" in capsys.readouterr().out


def test_notices_reach_a_pipe_as_utf8(tmp_path):
    # a NOTICE names authors in any script; sent to a file or another program
    # (a pipe), it must arrive whole, on Windows too
    folder = model_folder(tmp_path / "model")
    (folder / "NOTICE").write_text("Ada Writer \u2192 Fox Stories, \u00e9t\u00e9\n", encoding="utf-8")
    out = subprocess.run([sys.executable, "-c", "from wpt.chat import main; main()", str(folder), "--about"],
                         capture_output=True, check=True).stdout
    assert out.replace(b"\r\n", b"\n") == "Ada Writer \u2192 Fox Stories, \u00e9t\u00e9\n".encode()


def test_the_scheduler_s_times_can_be_read_from_a_run_s_record_on_the_same_setup(dock, tmp_path, monkeypatch, capsys):
    # --scheduler-costs reads a record's
    # times instead of measuring them; another setup is refused
    folder = model_folder(tmp_path / "model")
    monkeypatch.setenv("DOCK", dock)
    monkeypatch.chdir(tmp_path)
    config = load_model(folder).config
    block = load_drafter(folder).block
    dock_api.write_record(dock, "run", COSTS_FILE, costs_file([1.0] * (block + 1), costs_setup(config, 1, block, "cpu")))
    dock_api.write_record(dock, "other", COSTS_FILE, costs_file([1.0] * 5, costs_setup(config, 1, block - 1, "cpu")))
    monkeypatch.setattr("wpt.chat.measure_costs", lambda *args: pytest.fail("the times are read, not measured"))
    monkeypatch.setattr("wpt.chat.select_device", lambda: torch.device("cpu"))
    answers = iter(["the", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(answers))
    main([str(folder), "--scheduler-costs", "run", "--max-new-tokens", "3"])
    # the 3 tokens are random and may hold line breaks, so "the" starts a line
    # of the output but that line is not always the last one
    assert "\nthe" in capsys.readouterr().out
    with pytest.raises(SystemExit, match=f"ValueError: .*another setup: draft {block - 1}, here {block}"):
        main([str(folder), "--scheduler-costs", "other"])
    with pytest.raises(SystemExit, match="MissingFile"):
        main([str(folder), "--scheduler-costs", "none"])


def test_a_chat_is_a_conversation_in_the_current_shape(tmp_path, monkeypatch):
    # what --chat holds is a chat-format conversation that a depot accepts as an item as it is
    folder = model_folder(tmp_path / "model")
    typed = iter(["hello", ""])
    monkeypatch.setattr("builtins.input", lambda prompt: next(typed))
    asked = []
    monkeypatch.setattr("wpt.chat.answer", lambda model, tokenizer, conversation, *rest: (
        asked.append(json.loads(json.dumps(conversation))) or ([{"type": "text", "text": "hi"}], "hi")))
    main([str(folder), "--chat"])
    depot = Depot.new(tmp_path / "depot", "d")
    depot.add_license("MIT", "MIT License", "Permission is hereby granted.")
    depot.add([NewText(kind="conversation", content=json.dumps(asked[0]), licenses=("MIT",))],
              Declaration("Ada Writer", "ada@example.org", True))


def test_the_kernels_named_reach_the_attention_before_the_model_loads_and_one_that_cannot_work_stops_the_command(
        tmp_path, monkeypatch, capsys):
    # --kernels and WPT_KERNELS name the form
    # for the device; a form that cannot work stops the command
    import wpt.chat

    folder = model_folder(tmp_path / "model")
    monkeypatch.setattr("builtins.input", lambda prompt: "")
    asked = []
    real = wpt.chat.kernels

    def watching(device, form):
        asked.append(form)
        return real(device, form)

    monkeypatch.setattr(wpt.chat, "kernels", watching)
    monkeypatch.setattr(wpt.chat, "select_device", lambda: torch.device("cpu"))
    monkeypatch.delenv("WPT_KERNELS", raising=False)
    main([str(folder)])
    assert asked == []  # unnamed on the CPU: nothing to decide

    monkeypatch.setenv("WPT_KERNELS", "triton")  # the environment names it; here no GPU can run it
    with pytest.raises(SystemExit) as stopped:
        main([str(folder)])
    assert asked == ["triton"] and "KernelUnavailable: Triton kernels run on a GPU" in str(stopped.value)
    monkeypatch.delenv("WPT_KERNELS")
    with pytest.raises(SystemExit) as stopped:
        main([str(folder), "--kernels", "tilelang"])
    assert asked == ["triton", "tilelang"] and "KernelUnavailable: TileLang kernels run on a GPU" in str(stopped.value)
    main([str(folder), "--kernels", "pytorch"])  # the PyTorch form works anywhere
    assert asked == ["triton", "tilelang", "pytorch"]

    monkeypatch.setenv("WPT_KERNELS", "fast")
    with pytest.raises(SystemExit) as refused:
        main([str(folder)])
    assert refused.value.code == 2 and "WPT_KERNELS='fast': not one of tilelang, triton, pytorch" in \
        capsys.readouterr().err


def test_the_end_of_the_input_quits_like_an_empty_line_and_a_byte_order_mark_is_not_a_prompt(
        tmp_path, monkeypatch, capsys):
    # prompts piped in end with the input, with no traceback; PowerShell starts a file it pipes in with a byte
    # order mark, which is not part of the first prompt
    import io

    folder = model_folder(tmp_path / "model")
    monkeypatch.setattr("wpt.chat.select_device", lambda: torch.device("cpu"))
    asked = []
    monkeypatch.setattr("wpt.chat.answer", lambda model, tokenizer, conversation, *rest: (
        asked.append([m["content"][0]["text"] for m in conversation["messages"]]) or ([], "ok")))
    for piped in (b"\xef\xbb\xbffirst\nsecond", b"\xef\xbb\xbffirst\nsecond\n"):
        asked.clear()
        monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(piped), encoding="ascii"))
        main([str(folder), "--chat"])  # returns: no EOFError
        assert asked == [["first"], ["first", "second"]]
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b"\xef\xbb\xbfthe\nfox"), encoding="ascii"))
    main([str(folder), "--max-new-tokens", "3"])
    out = capsys.readouterr().out
    assert "> the" in out and "> fox" in out and "\ufeff" not in out
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(b""), encoding="ascii"))
    main([str(folder)])  # an input with nothing in it


def test_a_program_that_pipes_its_prompts_in_gets_a_clean_end(tmp_path):
    folder = model_folder(tmp_path / "model")
    done = subprocess.run([sys.executable, "-c", "from wpt.chat import main; main()", str(folder), "--chat"],
                          input=b"\xef\xbb\xbf", capture_output=True)
    assert done.returncode == 0 and b"Traceback" not in done.stderr, done.stderr
