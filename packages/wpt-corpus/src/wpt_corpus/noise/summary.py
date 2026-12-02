"""The summary of the noise found: for every texts and each tag, how many
texts each rule touched and how many characters it covers, and the share of
the group's characters that makes. Two pseudo-rules sum the rules up:
NOISE, the characters any noise rule covers, and CUT, those any rule that
cuts covers.

A long text comes as pieces, which can fall in different slices of a run:
the summary keeps the ids of the long texts it met apart, so that summaries
of several slices add up to the summary of them all (merge), each text
counted once.

    Summary()                 empty
    Summary.add(line, pieced)     one counts line (wpt_corpus.noise.detect.counts), of a piece or not
    Summary.merge(state)      a summary's state added
    Summary.state()           what it holds, as JSON
    Summary.table()           the summary as markdown tables
"""

from .rules import BY_NAME, RULES

ALL = "(all)"  # the group of every text
NOISE, CUT = "(noise)", "(cut)"


def _empty() -> dict:
    return {"texts": 0, "pieced": set(), "passages": 0, "characters": 0}


class Summary:
    def __init__(self):
        self.groups = {}  # group: {"texts", "pieced", "characters", "rules": {rule: _empty()}}

    def _group(self, name: str) -> dict:
        if name not in self.groups:
            self.groups[name] = {"texts": 0, "pieced": set(), "characters": 0, "rules": {}}
        return self.groups[name]

    def add(self, line: dict, pieced: bool):
        touched = {name: held for name, held in line["rules"].items()}
        if line["noise"]:
            touched[NOISE] = [sum(held[0] for name, held in line["rules"].items() if BY_NAME[name].noise),
                              line["noise"]]
        if line["cut"]:
            touched[CUT] = [sum(held[0] for name, held in line["rules"].items() if BY_NAME[name].cut), line["cut"]]
        for name in [ALL, *line["tags"]]:
            group = self._group(name)
            group["characters"] += line["characters"]
            if pieced:
                group["pieced"].add(line["id"])
            else:
                group["texts"] += 1
            for rule, (count, characters) in touched.items():
                held = group["rules"].setdefault(rule, _empty())
                if pieced:
                    held["pieced"].add(line["id"])
                else:
                    held["texts"] += 1
                held["passages"] += count
                held["characters"] += characters

    def merge(self, state: dict):
        for name, other in state.items():
            group = self._group(name)
            group["texts"] += other["texts"]
            group["pieced"].update(other["pieced"])
            group["characters"] += other["characters"]
            for rule, found in other["rules"].items():
                held = group["rules"].setdefault(rule, _empty())
                held["texts"] += found["texts"]
                held["pieced"].update(found["pieced"])
                held["passages"] += found["passages"]
                held["characters"] += found["characters"]

    def state(self) -> dict:
        return {name: {"texts": group["texts"], "pieced": sorted(group["pieced"]), "characters": group["characters"],
                       "rules": {rule: {**held, "pieced": sorted(held["pieced"])}
                                 for rule, held in sorted(group["rules"].items())}}
                for name, group in sorted(self.groups.items())}

    def rows(self) -> list[dict]:
        """One row a group and a rule that touched it: {group, rule, action, texts touched, texts, characters,
        share}, the group of every text first, then each tag, the rules in the order of RULES."""
        order = [NOISE, CUT, *(one.name for one in RULES)]
        found = []
        for name in [ALL, *sorted(one for one in self.groups if one != ALL)]:
            group = self.groups.get(name)
            if group is None:
                continue
            for rule in order:
                held = group["rules"].get(rule)
                if held is None:
                    continue
                found.append({"group": name, "rule": rule, "action": _action(rule),
                              "touched": held["texts"] + len(held["pieced"]),
                              "texts": group["texts"] + len(group["pieced"]), "characters": held["characters"],
                              "share": held["characters"] / group["characters"] if group["characters"] else 0.0})
        return found

    def table(self) -> str:
        """The rows as markdown: a table for every text, then one for the tags."""
        rows = self.rows()
        head = ("| rule | action | texts touched | of texts | characters | share |\n"
                "|---|---|---:|---:|---:|---:|\n")
        every = "".join(_row(one) for one in rows if one["group"] == ALL)
        tags = "".join(f"| {one['group']} " + _row(one) for one in rows if one["group"] != ALL)
        text = "# Noise found\n\n## Every text\n\n" + head + every
        if tags:
            text += "\n## By tag\n\n| tag " + head.replace("\n|---", "\n|---|---", 1) + tags
        return text


def _action(rule: str) -> str:
    if rule in (NOISE, CUT):
        return "sum"
    found = BY_NAME[rule]
    return "cut" if found.cut else ("count" if found.noise else "measure")


def _row(one: dict) -> str:
    return (f"| {one['rule']} | {one['action']} | {one['touched']:,} | {one['texts']:,} | {one['characters']:,} | "
            f"{one['share']:.2%} |\n")
