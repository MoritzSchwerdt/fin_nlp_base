"""The agent guides (AGENTS.md, docs/ARCHITECTURE.md, docs/DEBUGGING.md) name only things that exist: repository paths
and files, `fincf.*` names, `Class.method`, names said to be "in `fincf/x.py`", run.py commands, flags and stages,
config keys, notebooks and tests. Read from the source files (ast); nothing is imported. When this fails after a
rename, update the guide."""
import ast
import re
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
GUIDES = [ROOT / "AGENTS.md", ROOT / "docs" / "ARCHITECTURE.md", ROOT / "docs" / "DEBUGGING.md"]
RUNTIME = ("data/", "configs/", "experiments/")       # outputs, ignored or machine-specific
CODE = r"[\w.-]+\.(?:py|md|yaml|ipynb|txt|toml|js|css|html)"   # a repository file (outputs such as .csv, .json are not checked)
MODULES = "analysis|stats|store|interfaces|pipeline|precomputed|counterfactuals|calibration|events|neutering|spans|linking|portfolio|tables"


def names(path):
    """Top-level functions, classes, assignments and imports of a Python file; methods and self.attributes of its classes."""
    out = set()
    for n in ast.parse(path.read_text()).body:
        if isinstance(n, (ast.FunctionDef, ast.ClassDef)):
            out.add(n.name)
        if isinstance(n, ast.ClassDef):
            for m in ast.walk(n):
                if isinstance(m, ast.FunctionDef):
                    out.add(m.name)
                elif isinstance(m, ast.Attribute) and isinstance(m.value, ast.Name) and m.value.id == "self" and isinstance(m.ctx, ast.Store):
                    out.add(m.attr)
        elif isinstance(n, ast.Assign):
            out |= {t.id for t in n.targets if isinstance(t, ast.Name)}
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            out |= {(a.asname or a.name).split(".")[0] for a in n.names}
    return out


def module(dotted):
    """'fincf.a.b' -> (the file of the longest prefix that is a module, the rest of the name)."""
    parts = dotted.split(".")
    for i in range(len(parts), 0, -1):
        base = ROOT.joinpath(*parts[:i])
        for f in (base.with_suffix(".py"), base / "__init__.py"):
            if f.exists():
                return f, parts[i:]
    return None, parts


def config_has(cfg, key):
    node = cfg
    for part in key.split("."):
        if isinstance(node, dict) and re.fullmatch(r"<\w+>", part) and node:
            node = next(iter(node.values()))
        elif isinstance(node, dict) and part in node:
            node = node[part]
        else:
            return False
    return True


def test_guides_name_only_what_exists():
    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    run_py = (ROOT / "run.py").read_text()
    commands = set(re.findall(r'"(\w+)"', re.search(r'"command", choices=\[([^\]]+)\]', run_py).group(1)))
    flags = set(re.findall(r'add_argument\("(--[\w-]+)"', run_py)) | {"--help"}
    stages = set(re.findall(r'"(\w+)"', re.search(r"STAGES = \[([^\]]+)\]", (ROOT / "fincf" / "pipeline.py").read_text()).group(1)))
    tests = {n for f in (ROOT / "tests").glob("test_*.py") for n in names(f)}
    top = {p.name for p in ROOT.iterdir()}
    files = {f.name for d in ("fincf", "tests", "notebooks", "docs", "labeler") for f in (ROOT / d).rglob("*")} | top
    defined = {}   # name -> files defining it
    for f in list((ROOT / "fincf").rglob("*.py")) + [ROOT / "run.py"]:
        for n in names(f):
            defined.setdefault(n, set()).add(f)
    bad = []

    def command(text, where):
        for cmd in re.findall(r"(?:^|python )run\.py (\w+)", text):
            if cmd not in commands | {"COMMAND"}:
                bad.append(f"{where}: run.py command `{cmd}` does not exist")
        if "run.py" in text or text.startswith("--"):
            bad.extend(f"{where}: flag `{f}` does not exist" for f in re.findall(r"(?<![\w-])(--[\w-]+)", text.split("#")[0]) if f not in flags)
            for lst in re.findall(r"--(?:stages|force) ((?:[a-z]+ ?)+)", text.split("#")[0]):
                bad.extend(f"{where}: stage `{s}` does not exist" for s in lst.split() if s not in stages)

    sources = " ".join(f.read_text() for d in ("fincf", "labeler", "notebooks") for f in (ROOT / d).rglob("*")
                       if f.suffix in (".py", ".ipynb")) + run_py
    sources = re.sub(r"\s+", " ", sources.replace("`", "").replace('\\"', '"'))
    for guide in GUIDES:
        text, g = guide.read_text(), guide.name
        for tok in re.findall(r"`((?:\w+Error|KeyError|ValueError): [^`\n]+)`", text):   # quoted messages: as the code writes them
            for part in re.split(r"\.\.\.|<\w+>", tok.split(": ", 1)[1]):
                if len(part.strip()) >= 6 and part.strip() not in sources:
                    bad.append(f"{g}: message `{tok}` not in the code ({part.strip()!r})")
        for line in text.splitlines():   # modules table: | `file.py` | ... | `name`, ... | : each name is defined in the file(s)
            cells = line.split("|")
            if len(cells) > 4 and re.fullmatch(r"`[\w/.-]+`(?:, `[\w/.-]+`)*", cells[1].strip()) and ".py`" in cells[1]:
                have = set().union(*(names(ROOT / f) for f in re.findall(r"`((?:fincf|labeler|tests)/[\w/]+\.py)`", cells[1])))
                bad.extend(f"{g}: `{n}` is not in {cells[1].strip()}" for n in re.findall(r"`([A-Za-z_]\w*)`", cells[3]) if n not in have)
        for line in text.splitlines():   # "`a`, `b` in `fincf/x.py`": each name must be defined in that file
            for seg in re.split(r"\||;", line):
                last = 0
                for m in re.finditer(r"\bin `((?:fincf|labeler|tests)/[\w/]+\.py)`", seg):
                    have = names(ROOT / m.group(1)) if (ROOT / m.group(1)).exists() else set()
                    for n in re.findall(r"`([A-Za-z_]\w*(?:\.\w+)?)`", seg[last:m.start()]):
                        if n.split(".")[-1] not in have and not config_has(cfg, n):
                            bad.append(f"{g}: `{n}` is not in {m.group(1)}")
                    last = m.end()
        for tok in re.findall(r"`([^`\n]+)`", text):
            t = tok.strip()
            key = t.split(":")[0].strip()
            is_key = (bool(re.fullmatch(r"[a-z_]+(\.[\w<>]+)+", key)) and key.split(".")[0] in cfg and not re.fullmatch(CODE, key)
                      and not re.search(r"\.(csv|json|jsonl|parquet|npz|tex|log)$", key))   # output files: smoke.csv
            if re.fullmatch(r"[\w./-]+/[\w./-]*", t):
                if t.split("/")[0] in top and not t.startswith(RUNTIME) and not (ROOT / t).exists():
                    bad.append(f"{g}: path `{t}` does not exist")
            elif re.fullmatch(CODE, t):
                if t not in files:
                    bad.append(f"{g}: file `{t}` does not exist")
            elif re.fullmatch(r"fincf(\.\w+)+", t):
                f, rest = module(t)
                if f is None or (rest and rest[0] not in names(f)):
                    bad.append(f"{g}: `{t}` not found")
            elif re.fullmatch(r"[A-Z]\w*\.\w+", t):
                cls, attr = t.split(".")
                if not any(attr in names(f) for f in defined.get(cls, ())):
                    bad.append(f"{g}: `{t}` not found")
            elif re.fullmatch(rf"(?:{MODULES})\.\w+", t) and not config_has(cfg, t):
                f, rest = module("fincf." + t)
                if f is None or (rest and rest[0] not in names(f)):
                    bad.append(f"{g}: `{t}` not found")
            elif re.fullmatch(r"test_\w+", t) and t not in tests:
                bad.append(f"{g}: test `{t}` not found")
            elif re.fullmatch(r"0\d_[a-z_]+", t) and not (ROOT / "notebooks" / f"{t}.ipynb").exists():
                bad.append(f"{g}: notebook `{t}` not found")
            if is_key and not config_has(cfg, key):
                bad.append(f"{g}: config key `{key}` not in config.yaml")
            command(t, g)
        for block in re.findall(r"```bash\n(.*?)```", text, re.S):
            for line in block.splitlines():
                command(line.strip(), g)
    assert not bad, "\n".join(bad)


def test_the_check_catches_a_stale_guide(tmp_path, monkeypatch):
    stale = tmp_path / "STALE.md"
    stale.write_text("Read `fincf/nowhere.py`, `fincf.pipeline.no_such_stage`, `Sample.no_method`, `treatments.no_key`,\n"
                     "`python run.py no_command`, `python run.py experiments --stages nostage --no-flag`, `test_nothing`.\n"
                     "| `fincf/store.py` | keys | `no_such_name` | pipeline |\n`ValueError: a message nobody writes`\n")
    monkeypatch.setattr(__import__(__name__), "GUIDES", [stale])
    try:
        test_guides_name_only_what_exists()
    except AssertionError as e:
        found = str(e)
    else:
        raise AssertionError("a stale guide passed")
    for what in ("fincf/nowhere.py", "no_such_stage", "Sample.no_method", "treatments.no_key", "no_command", "nostage", "--no-flag",
                 "test_nothing", "no_such_name", "a message nobody writes"):
        assert what in found, what
