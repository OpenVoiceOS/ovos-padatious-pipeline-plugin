"""Compare the tables and examples of README.md and docs/ with the source files.

It reads the source as an AST. It imports only the standard library, never the package.
Run it from any folder. Exit 0 means no difference; exit 1 means a difference.
"""
import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG = ROOT / "ovos_padatious"
FAILS = []


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


def tree(rel):
    return ast.parse(read(rel))


def check(label, got, want):
    if got != want:
        FAILS.append(f"{label}: docs {got!r}, source {want!r}")


def rows(rel, header):
    """The cells of the table of ``rel`` whose header line starts with ``header``."""
    lines = read(rel).splitlines()
    start = next((i for i, line in enumerate(lines) if line.startswith(header)), None)
    if start is None:
        FAILS.append(f"{rel}: no table {header!r}")
        return []
    out = []
    for line in lines[start + 2:]:
        if not line.startswith("|"):
            break
        out.append([c.strip() for c in line.strip().strip("|").split("|")])
    return out


def constants():
    """name -> value of every constant assignment in the package."""
    found = {}
    for path in PKG.glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        found[(path.name, target.id)] = node.value.value
                    elif isinstance(target, ast.Attribute):
                        found[(path.name, target.attr)] = node.value.value
    return found


def config_defaults():
    """Configuration key -> default, from the ``self.config.get`` calls of opm.py."""
    consts = constants()
    found = {}
    nodes = list(ast.walk(tree("ovos_padatious/opm.py")))

    def is_get(node):
        return (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get" and ast.unparse(node.func.value) == "self.config")

    for node in nodes:
        if isinstance(node, ast.BoolOp) and is_get(node.values[0]):
            key = node.values[0].args[0].value
            other = node.values[1]
            found[key] = ast.literal_eval(other) if isinstance(other, (ast.Constant, ast.List)) else None
    for node in nodes:  # a key with no default that is only a condition is off by default
        if isinstance(node, (ast.If, ast.IfExp)) and is_get(node.test) and len(node.test.args) == 1:
            found[node.test.args[0].value] = False
    for node in nodes:
        if is_get(node):
            key = node.args[0].value
            if len(node.args) > 1:
                default = node.args[1]
                if isinstance(default, ast.Name):
                    found[key] = consts[("opm.py", default.id)]
                else:
                    found[key] = ast.literal_eval(default)
            else:
                found.setdefault(key, None)
    return found


def check_config():
    defaults = config_defaults()
    table = {r[0].strip("`"): json.loads(r[1].strip("`")) for r in rows("README.md", "| Key |")}
    check("README key table", sorted(table), sorted(defaults))
    for key, value in table.items():
        check(f"default of {key}", value, defaults.get(key))
    block = re.search(r"```json\n(.*?)```", read("README.md"), re.S).group(1)
    for key, value in json.loads(block)["intents"]["ovos-padatious-pipeline-plugin"].items():
        check(f"JSON block {key}", value, defaults.get(key))
    print(f"configuration keys compared: {len(table)}")


def check_entry_point():
    name = re.search(r'\[project\.entry-points\."opm\.pipeline"\]\n"([^"]+)"', read("pyproject.toml")).group(1)
    ids = [r[0].strip("`") for r in rows("README.md", "| Pipeline id |")]
    check("pipeline ids", ids, [f"{name}-high", f"{name}-medium", f"{name}-low"])
    print(f"pipeline ids compared: {len(ids)}")


def check_bus():
    spec = {}
    for node in ast.walk(tree("ovos_padatious/opm.py")):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "self.bus.on":
            topic, handler = node.args
            if isinstance(topic, ast.Constant):
                topic = topic.value
            else:  # SpecMessage.INTENT_REGISTER_TEMPLATE -> ovos.intent.register.template
                topic = "ovos." + topic.attr.lower().replace("_", ".")
            spec[topic] = handler.attr
    table = {r[0].strip("`"): r[1].strip("`") for r in rows("docs/ovos_pipeline.md", "| Topic | Handler |")}
    check("bus topics", table, spec)
    print(f"bus topics compared: {len(table)}")


def check_languages():
    langs = None
    for node in ast.walk(tree("ovos_padatious/opm.py")):
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", "") == "LANGS":
            langs = ast.literal_eval(node.value)
    listed = []
    for tag, answer in rows("docs/matching.md", "| Language |"):
        code = tag.strip("`").split("-")[0]
        check(f"stemmer for {tag}", answer, f"yes (`{code}`)" if code in langs else "no")
        if code in langs:
            listed.append(code)
    others = re.search(r"The other entries are (.*)\.\n", read("docs/matching.md")).group(1)
    check("other stemmer entries", re.findall(r"`(\w+)`", others), sorted(set(langs) - set(listed)))
    print(f"stemmer entries compared: {len(langs)}")


def check_limits():
    consts = constants()
    table = rows("docs/architecture.md", "| Constant |")
    for name, value, rel, _ in table:
        check(name, json.loads(value.strip("`")), consts.get((rel.strip("`"), name.strip("`"))))
    print(f"constants compared: {len(table)}")


def signature(func):
    args = [a.arg for a in func.args.args if a.arg != "self"]
    defaults = [ast.unparse(d) for d in func.args.defaults]
    return list(zip(args, [None] * (len(args) - len(defaults)) + defaults))


def check_signatures():
    methods = {}
    for rel in ("ovos_padatious/intent_container.py", "ovos_padatious/domain_container.py"):
        for node in tree(rel).body:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        key = node.name if item.name == "__init__" else f"{node.name}.{item.name}"
                        methods[key] = signature(item)
    count = 0
    for block in re.findall(r"```python\n(.*?)```", read("docs/api_reference.md"), re.S):
        for line in block.splitlines():
            if not line.startswith(("IntentContainer", "DomainIntentContainer")):
                continue
            call = ast.parse(line).body[0].value
            name = ast.unparse(call.func)
            got = [(a.id, None) for a in call.args]
            got += [(k.arg, ast.unparse(k.value)) for k in call.keywords]
            want = methods.get(name)
            if name.endswith(".refresh"):
                want = []  # refresh(stop) has a default that only the pipeline passes
            check(f"signature of {name}", got, want)
            count += 1
    print(f"signatures compared: {count}")


def asserted_matches():
    """utterance -> (intent, slots or None) that tests/test_pipeline.py asserts."""
    found, utterance = {}, None
    for node in ast.walk(tree("tests/test_pipeline.py")):
        if isinstance(node, ast.FunctionDef) and node.name == "test_padatious_intent":
            variables, current = {}, None
            for stmt in node.body:
                if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Constant):
                    variables[stmt.targets[0].id] = stmt.value.value
                elif isinstance(stmt, ast.Assign) and "calc_intent" in ast.unparse(stmt.value):
                    arg = stmt.value.args[0]
                    current = arg.value if isinstance(arg, ast.Constant) else variables[arg.id]
                    found[current] = [None, None]
                elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                    call = stmt.value
                    if ast.unparse(call.func) == "self.assertEqual" and current:
                        left = ast.unparse(call.args[0])
                        if left == "intent.name":
                            found[current][0] = call.args[1].value
                        elif left == "intent.matches":
                            found[current][1] = ast.literal_eval(call.args[1])
    return found


def check_utterances():
    asserted = asserted_matches()
    table = rows("docs/matching.md", "| Utterance |")
    for utterance, intent, slots, _ in table:
        utterance = utterance.strip("`")
        if utterance not in asserted:
            FAILS.append(f"utterance {utterance!r} is not in tests/test_pipeline.py")
            continue
        name, matches = asserted[utterance]
        check(f"intent of {utterance!r}", intent.strip("`"), name)
        pairs = dict(re.findall(r"`(\w+)` = `(\w+)`", slots))
        check(f"slots of {utterance!r}", pairs, matches or {})
    lines = {line for node in ast.walk(tree("tests/test_pipeline.py"))
             if isinstance(node, ast.Constant) and isinstance(node.value, str)
             for line in node.value.split("\n")}
    block = re.search(r"```text\n(.*?)```", read("docs/matching.md"), re.S).group(1)
    for line in block.splitlines():
        if line and not line.startswith("#") and line not in lines:
            FAILS.append(f"template {line!r} is not in tests/test_pipeline.py")
    print(f"utterances compared: {len(table)}")


def check_readme_example():
    """The README example uses the intents and the answer of TestIntentContainer.test_overlap."""
    code = re.search(r"```python\n(.*?)```", read("README.md"), re.S).group(1)
    intents, query, expected = {}, None, None
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "container.add_intent":
            intents[node.args[0].value] = ast.literal_eval(node.args[1])
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "container.calc_intent":
            query = node.args[0].value
    expected = re.search(r"print\(result\.name\)\s+# (\S+)", code).group(1)
    conf = re.search(r"print\(result\.conf\)\s+# (\S+)", code).group(1)

    test_intents, test_query, test_name = {}, None, None
    for node in ast.walk(tree("tests/test_container.py")):
        if isinstance(node, ast.FunctionDef) and node.name == "test_overlap":
            for call in (n for n in ast.walk(node) if isinstance(n, ast.Call)):
                func = ast.unparse(call.func)
                if func == "self.cont.add_intent":
                    test_intents[call.args[0].value] = ast.literal_eval(call.args[1])
                if func == "self.cont.calc_intent":
                    test_query = call.args[0].value
            for stmt in (n for n in ast.walk(node) if isinstance(n, ast.Assert)):
                test_name = stmt.test.comparators[0].value
    check("README intents", intents, test_intents)
    check("README query", query, test_query)
    check("README answer", expected, test_name)
    exact = [k.value.value for n in ast.walk(tree("ovos_padatious/intent_container.py"))
             if isinstance(n, ast.Call) and ast.unparse(n.func) == "MatchData"
             for k in n.keywords if k.arg == "conf" and isinstance(k.value, ast.Constant) and k.value.value]
    check("README exact score", [float(conf)], exact)
    print(f"README example intents compared: {len(intents)}")


for step in (check_config, check_entry_point, check_bus, check_languages, check_limits,
             check_signatures, check_utterances, check_readme_example):
    step()
for fail in FAILS:
    print("FAIL", fail)
print(f"differences: {len(FAILS)}")
sys.exit(1 if FAILS else 0)
