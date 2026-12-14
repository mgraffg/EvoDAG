# Copyright 2024 Mario Graff Guerrero

# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at

#     http://www.apache.org/licenses/LICENSE-2.0

# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Download and prepare the regression suite OpenML-CTR23 with its splits.

    python benchmarks/regression/datasets.py
    python benchmarks/regression/datasets.py --datasets abalone kin8nm
    python benchmarks/regression/datasets.py --list
    python benchmarks/regression/datasets.py --force
    python benchmarks/regression/datasets.py --root DIR
    python benchmarks/regression/datasets.py --check-suite

The suite is OpenML study 353 (Fischer, Harutyunyan, Feurer and Bischl,
*OpenML-CTR23 - A curated tabular regression benchmarking suite*, AutoML
Conference 2023, workshop track); ``benchmarks/regression/README.md`` explains
the choice. Every dataset is an OpenML task, and the train/test splits are the
ones the task defines (``api_splits``), all repeats and folds.

Where the files go: ``--root``, else the environment variable
``EVODAG_EXPERIMENTS``, else the directory ``experiments`` at the root of the
repository, which git ignores. Inside it everything is in ``regression/``:
``raw/<name>/`` has the OpenML descriptions (JSON), the data and the splits
(ARFF), ``data/<name>.npz`` the prepared data and ``data/manifest.json`` one
entry per dataset.

Preparation rules:

1. The ARFF file is read with the standard library; ``?`` is a missing value.
2. The target of the task, the ``ignore_attribute`` and the
   ``row_id_attribute`` of the dataset are not variables.
3. Numeric columns keep their values (missing: ``NaN``); nominal and string
   columns are replaced by the position of each value in the sorted list of
   the distinct values of the column, where a missing value is the category
   ``?`` (the rule of ``benchmarks/ecj2022/datasets.py``).
4. ``test_fold[r, i]`` is the fold in which example ``i`` is a test example in
   repeat ``r`` (``-1``: never, the training part of a holdout).
   The manifest's ``n_missing`` counts these ``NaN``.
5. :func:`split` returns the rows of one fold, imputing each missing value by
   the median of the training rows of its column (0 if all are missing).

Only the standard library and NumPy are used.
"""
import argparse
import hashlib
import json
import math
import os
import shutil
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

API = "https://www.openml.org/api/v1/json"
STUDY = 353
ENV_ROOT = "EVODAG_EXPERIMENTS"
SUBDIR = "regression"
USER_AGENT = "evodag-benchmarks"


@dataclass
class Spec:
    """One task of the suite: the OpenML task and dataset ids, the dataset
    name (used in the file names), the target of the task, the md5 of the
    ARFF data file that OpenML publishes, and the sha256 of the data and of
    the splits files, pinned after the first successful run. ``ignore``
    lists attributes dropped besides those OpenML marks as ignored (for an
    ignore list that OpenML truncated)."""
    name: str
    task_id: int
    data_id: int
    target: str
    md5: str
    sha256_data: Optional[str] = None
    sha256_splits: Optional[str] = None
    ignore: Tuple[str, ...] = ()

    @property
    def task_url(self):
        return "%s/task/%d" % (API, self.task_id)

    @property
    def data_url(self):
        return "%s/data/%d" % (API, self.data_id)

    @property
    def qualities_url(self):
        return "%s/data/qualities/%d" % (API, self.data_id)


def _spec(name, task_id, data_id, target, md5, sha256_data=None,
          sha256_splits=None, ignore=()):
    return Spec(name, task_id, data_id, target, md5, sha256_data,
                sha256_splits, tuple(ignore))


# the 35 tasks of OpenML study 353, in its order; the sha256 digests are
# those of the first successful run and are verified on later downloads
SPECS = [
    _spec("abalone", 361234, 44956, "rings",
          "81f6d8b4dce14710077ab88389254d83",
          sha256_data="148af233543e257b41b2ad79b4c3a22116be68d8f7a177a1bd108ce94402c8f4",
          sha256_splits="bc6916615a72d37e5147fa3872b577774536f4effb258fc7333bf0f1a961f5f2"),
    _spec("airfoil_self_noise", 361235, 44957, "sound_pressure",
          "60e512ce65710079292e99a3acc71886",
          sha256_data="27c5c925f7f81911e9bd4664bba3656d2558d9ba301a6a0a617fac4b5797117a",
          sha256_splits="3e340fc2126471fbad7f530027b0acad4add46180fa6cb6c3d2b784dd596819a"),
    _spec("auction_verification", 361236, 44958, "verification.time",
          "fee9a1bd5d59943c9a83508a401821c8",
          sha256_data="f0dcaf7165b3235a6031395f2068bb7833bfbeb32c263713cf8834bd679a4d97",
          sha256_splits="e0cad03b12a1a12d9d81877357311d2f43f58302e858fd15a9cca860be96ed5f"),
    _spec("concrete_compressive_strength", 361237, 44959, "strength",
          "1906eae71bd8b8142d079a4b966549ac",
          sha256_data="510beb3f50cba7907815b611af40edf14eb75902995bb9d7bccb40db156cf8ec",
          sha256_splits="f38ae897f55ddd13ce89f359501297ffc772ae9fcdf3dc77b065637f4f1314a0"),
    _spec("physiochemical_protein", 361241, 44963, "RMSD",
          "a7e9bb5d3d78ac0c5aad3edcb26404b0",
          sha256_data="2b1ff847f0eafa74cd582f789273bdca9c43decf8c46910d6e2a2f51ffddb9fc",
          sha256_splits="2964ca7773d86df227b08620924003329edc9b951a0fb05e8b76760e4d3f50b6"),
    _spec("superconductivity", 361242, 44964, "critical_temp",
          "14f13f8994cf3e2fb32a667e0818a522",
          sha256_data="fdd7d82630afd1b35718bcd1772403db6068d85ec4a1cd8b8dc3b9ca0e0440c8",
          sha256_splits="9a4af8203ec0c43d27a888693e588d9d09ae94c6a8015ef56676643981b7d381"),
    _spec("geographical_origin_of_music", 361243, 44965, "latitude",
          "a5a6222b5b79a8a0bb441667766d41b0",
          sha256_data="56fda911ab67dbccc093345d5e8e112ee40186899c20a8dc8f29bd15b063adb8",
          sha256_splits="1a15788aa588d73b4bb60b344f4951e54637a179e85882b005ebfca43e949c67"),
    _spec("solar_flare", 361244, 44966, "c_class_flares",
          "f8b0a7c961d3329e1bcea52c724bd724",
          sha256_data="34f377d0c949b0a35e7b6ce5fd9854f4154842dd03e46d24cfcebe2d5c267794",
          sha256_splits="a1dc54b092485ede1b493f94e963e1ba4995f15998aec0f26c78696bab7832c9"),
    _spec("naval_propulsion_plant", 361247, 44969,
          "gt_compressor_decay_state_coefficient",
          "27484a3481ad60205656f6b6b191996b",
          sha256_data="566a503cb6bcd1166f79346cadef9101a4be46573471b80158a6419fd0deea58",
          sha256_splits="07a69cf82f2c6315ba42a9e8dbc3f63b9f6f2ad505f1f936311aa84b2b92ab3d"),
    _spec("white_wine", 361249, 44971, "quality",
          "06231dd5ef55e3a9d5038f4f3ad88598",
          sha256_data="bf6ded4123efe6be1ed2998736794fdbac3a65aca6d08cd349bd750393dc58ba",
          sha256_splits="7362611ccd3bf5987a4da5564c9407637b4442aac4428e4008fe776505595b2a"),
    _spec("red_wine", 361250, 44972, "quality",
          "710b6653907aba6b655fd4a59fba71eb",
          sha256_data="48f5b09fb01b33ac1d6905c916d3c93f578c63b6ff4cc87db2b06e05839b484d",
          sha256_splits="92fce9051e060fe70e508061a2628f3876370c0920e5dbf317ea38e9f1f968b0"),
    _spec("grid_stability", 361251, 44973, "stab",
          "00e8b2c1d077474945d1604a6196c496",
          sha256_data="3e3e746b09ed94fac41732fe72912302c0b0a7b9ac683abf0db721299007d6a4",
          sha256_splits="3f1dbb7a65f4b45c8b48c166d658b7bbbf18fd2cc2e15fd103fc1c5aa7fd4712"),
    _spec("video_transcoding", 361252, 44974, "utime",
          "5ea7f591ea55b489e7057a523ce42a61",
          sha256_data="4842dde3ca6ad962c613e02b7b2627ba70e6cdd078a8be885b52d6ce8e3d49de",
          sha256_splits="6a2b15d6d59255c02205222e68dafd1baba0e25640aff770047e315da369d003"),
    # OpenML's ignore list of wave_energy is truncated ("energy12", "ener");
    # its description says the 16 absorbed powers, whose sum is the target,
    # are to be ignored, so energy13 .. energy16 are dropped here too
    _spec("wave_energy", 361253, 44975, "energy_total",
          "762a4638b1019db2db361d1c018e3e92",
          sha256_data="e16a2d7bb0b8d1594816aa44474cd1a6c4750498afe3ebe29d51fa5744144410",
          sha256_splits="4de7f3cb1eb9094b704d51c24e013e013a29cbf84744ebcf29324e4c7466660e",
          ignore=tuple("energy%d" % i for i in range(13, 17))),
    _spec("sarcos", 361254, 44976, "V22",
          "545e4913cdb8a638aa726af75381bd30",
          sha256_data="737ec889f0b6622917746d05f9737fad1c3cfb239114994ec65f718d79774d52",
          sha256_splits="ce551a62c83ab2af6091c5dc8afd819a8debe4bf437ab4ac6a0a17a4efb3ab6b"),
    _spec("california_housing", 361255, 44977, "medianHouseValue",
          "56bc58068c029c331ac77c474307be5e",
          sha256_data="8462bfde6053fab576dc98aa43ecd4cc7fb9d8af0337f72bdf60f0392734602a",
          sha256_splits="9f9c96fc2e1c16e4431bd7660aafbf011a791af6caaedead5e7d84f842f048f2"),
    _spec("cpu_activity", 361256, 44978, "usr",
          "3e455191b1758673b5bf27cbce427450",
          sha256_data="ab02dc78a837a939da07fb9d95269b563d4504cb849ede1c4b7b8c02e713ed89",
          sha256_splits="ed7d8acaecea555967876a883501273991c3014e9bb5bb3a6fc0037a16f23b40"),
    _spec("diamonds", 361257, 44979, "price",
          "e4c67fdd8852e51246cd03af91003046",
          sha256_data="16952a142b73f400d79f0d06c11f1e8ff853cdfe5372cb007ecb682ba1ae0b12",
          sha256_splits="283d4b42890169a00d36d863992da387bb5cd2d88320271ed89cde4b56b29299"),
    _spec("kin8nm", 361258, 44980, "y",
          "770fa9143a3f7e1c607189f1a20fde7b",
          sha256_data="81b4b681d4134670f04434e3815037c5ee9e2ea54551ebe2d8b7344dbc7b4210",
          sha256_splits="3248bed8fa404345476ea675a45e87c31104ef6f4698e16ddc0a17184f471bd7"),
    _spec("pumadyn32nh", 361259, 44981, "thetadd6",
          "79deeed4ec85cfd97ad9c98eeaed72d8",
          sha256_data="0756f4da4500b61e2025862e2b550ee83fc8684616b1a77cebf6dccd5e13d705",
          sha256_splits="586549dfa6b53fbaf4c6fdc01aaf9ba1b25df90f79d60e34245cb8f5444aaa59"),
    _spec("miami_housing", 361260, 44983, "SALE_PRC",
          "7a89f2ba4aa504d0df53b49b3204f426",
          sha256_data="a162b5645e7f06cb17226472b99e2d40ef42bf295a7f84058a5de2258d1a7e91",
          sha256_splits="9aabc1812438977f4ea07a8388fc53dae3244c6c2979ff61c858720e80090d6e"),
    _spec("cps88wages", 361261, 44984, "wage",
          "0aaf01140d0bd8624e0d186639ee9125",
          sha256_data="2bbaec07b4fc663edfbe3c3a0ef0b300516043195f36f5d1f69c38a8e9733306",
          sha256_splits="64450ee172ee314d512739340f55e470b0a0a6bcf5270141ceee6b00c0736e10"),
    _spec("socmob", 361264, 44987, "counts_for_sons_current_occupation",
          "d22f9d79db5ee0bfe8a484d123829981",
          sha256_data="299f17112726f2f67e3802ec99a3847930ff4e1c1cc6150736afbcbda406f8ac",
          sha256_splits="f9b3779ee3786e1ee1598d19ee52cd34e7ee137dc6d8340e780fa8fc2777284b"),
    _spec("kings_county", 361266, 44989, "price",
          "3cb78791be3a56d76c7860e2812d3185",
          sha256_data="a7495907f16be2a8ba92f9c7bff134d5d68c44145e0fed62a3492434a2697ed2",
          sha256_splits="e445dd8263c5c05c1de87115a401ec1cf4f033f2e0006f6f3a33e460fef6095b"),
    _spec("brazilian_houses", 361267, 44990, "total",
          "4035c290a9c383fbc7aa3dde90b11e40",
          sha256_data="094759fa443ddbcf885910e4a0fe291fdda5f226d30bc67df29840bef8781619",
          sha256_splits="25780d996a0d786159c4c790ffd5ae5004819afc3ee6b92c8807767ba18b7edf"),
    _spec("fps_benchmark", 361268, 44992, "FPS",
          "bc77721924c718bf45814def7a5aea6a",
          sha256_data="0a4488f0e01971e5a3bf8eaf07848da90b9acc555ddd7278c111ce4150017e38",
          sha256_splits="7c0b00cef46f8096809afb6a906502b596367e7b7c1fc107033721c41768e9e3"),
    _spec("health_insurance", 361269, 44993, "whrswk",
          "6c3993159d394af13ed909285a3927fa",
          sha256_data="f97193f812b47d30dc3ae87cd30fab5c468ef04893e7792933df873340514605",
          sha256_splits="cf48472994726f645f17bd41cc1083624d0278cad046c64bd77051ab4ef19cad"),
    _spec("fifa", 361272, 45012, "wage_eur",
          "ed275765771323948ebe41edea924016",
          sha256_data="00b905455c0717e88a08e3e2021437889fd6a91d869b936cb1f46fc66f6e8297",
          sha256_splits="6cc8bc0f792bdc003887e235ae774ddc210763dd7473257f834df1b4a58cc1bf"),
    _spec("Moneyball", 361616, 41021, "RS",
          "02c4e8eebda23a22df68cde0ec53c9de",
          sha256_data="1ef7013b57ff2ce89a0b8b25dc643ce7eca4b24d6b93785c2945983b2e8364e2",
          sha256_splits="2d0a0297085b3752c90a30063acd9181824db65ec8899b94867f94370a86e717"),
    _spec("energy_efficiency", 361617, 44960, "heating_load",
          "9e361531fc8e672174ddb393144a60c9",
          sha256_data="7d52e49858ff8785d6d4cfe36a4202ffcb0c83df084f1582e666e17a6fa69b24",
          sha256_splits="ceeed49ce4cfc7c08287f0fe9127029e497dce680f82904f915eabe8ad756e5a"),
    _spec("forest_fires", 361618, 44962, "area",
          "0de257b0ce71eb197e1c774a4071705b",
          sha256_data="25672c7dd97b7af4c00b5d5812c17f6fde8a9e422835e3610c730117c8d6e2b5",
          sha256_splits="ec7b21b4ee6c3c268fbbbb1b84a254c33d49220e745d21d07a44719e7a58aad2"),
    _spec("student_performance_por", 361619, 44967, "G3",
          "cee70f2a16e9c52694bf0bb77603b4e8",
          sha256_data="ab4db935dca19424413e68129cab61609d6340d83194f185bb4e74e2268e4bd6",
          sha256_splits="ff40cf66a1d57f9e48d640742e838d8f31aebb6b9f135fed27755a31ec8daa62"),
    _spec("QSAR_fish_toxicity", 361621, 44970, "LC50",
          "4900e250afcfee9d523aba87895260fe",
          sha256_data="29615a6772cd22cfd430183d25e971f8f5f576a757937a8f025c22fc7ab7714b",
          sha256_splits="0ec877b6affe88c590449a2252608b74854b3890e3e3d2e14125ca8ec5f97976"),
    _spec("cars", 361622, 44994, "Price",
          "5bec24b180a78f93968b13c0f26a7e34",
          sha256_data="98a42023fa9701a1266dcea95b0808807f33b1f346d24b5503d89048656ae48c",
          sha256_splits="0950062f90458f97f8b75b6403d8c8143d57f17bfa61c9e9f8ff4db08993255b"),
    _spec("space_ga", 361623, 45402, "ln_votes_pop",
          "920d059f61c6d88d34c653bdbdd04f26",
          sha256_data="417f4852334046bd927e71fbbe51557071fc3679cb053fe504ec13dfa0ba4291",
          sha256_splits="1452d0937bd4f3a56578ba20ff454ef815d260289566bd7b660d26edaf7ed4ae"),
]


# -- locations -------------------------------------------------------------

def resolve_root(root=None, environ=None):
    """The directory of this script's files: ``<experiments>/regression``,
    where ``<experiments>`` is ``root``, else ``EVODAG_EXPERIMENTS``, else
    ``experiments`` at the root of the repository."""
    environ = os.environ if environ is None else environ
    if root:
        base = Path(root)
    elif environ.get(ENV_ROOT):
        base = Path(environ[ENV_ROOT])
    else:
        base = Path(__file__).resolve().parents[2] / "experiments"
    return base / SUBDIR


def atomic_write(path, writer):
    """Call ``writer(file)`` on a temporary file and rename it to ``path``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as fpt:
        writer(fpt)
    os.replace(tmp, path)


# -- download --------------------------------------------------------------

def file_digest(path, algorithm="sha256"):
    "Hexadecimal digest of a file"
    digest = hashlib.new(algorithm)
    with open(path, "rb") as fpt:
        for chunk in iter(lambda: fpt.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url, dest, retries=3, pause=5.0):
    """Download ``url`` to ``dest`` through a ``.part`` file, trying up to
    ``retries`` times (redirects are followed)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    for attempt in range(1, retries + 1):
        try:
            print("downloading %s" % url, file=sys.stderr)
            with urllib.request.urlopen(request, timeout=300) as response, \
                    open(part, "wb") as out:
                shutil.copyfileobj(response, out, 1 << 20)
            os.replace(part, dest)
            return dest
        except (OSError, ValueError) as error:
            if attempt == retries:
                raise
            print("download failed (%s), retrying" % error, file=sys.stderr)
            time.sleep(pause)
    return dest


def cached(url, dest):
    "``dest``, downloading ``url`` first if it is not there"
    dest = Path(dest)
    if not dest.exists():
        download(url, dest)
    return dest


def read_json(url, dest):
    "The JSON document of ``url``, kept in ``dest``"
    with open(cached(url, dest), encoding="utf8") as fpt:
        return json.load(fpt)


def as_list(value):
    "An OpenML field that may be absent, a string or a list, as a list"
    if value is None or value == "":
        return []
    if isinstance(value, (list, tuple)):
        return [v for v in value if v not in (None, "")]
    return [value]


def describe_task(task):
    """Target, estimation procedure (type and parameters), the URL of the
    splits and the dataset id of a ``task/<id>`` document."""
    inputs = {item["name"]: item for item in task["task"]["input"]}
    source = inputs["source_data"]["data_set"]
    procedure = inputs["estimation_procedure"]["estimation_procedure"]
    parameters = {p["name"]: p.get("value")
                  for p in as_list(procedure.get("parameter"))}
    return {"target": source["target_feature"],
            "data_id": int(source["data_set_id"]),
            "type": procedure["type"], "parameters": parameters,
            "splits_url": procedure["data_splits_url"]}


def qualities(document):
    "The qualities of a ``data/qualities/<id>`` document as a dictionary"
    out = {}
    for item in as_list(document.get("data_qualities", {}).get("quality")):
        try:
            out[item["name"]] = float(item["value"])
        except (TypeError, ValueError, KeyError):
            continue
    return out


def check_digest(path, expected, algorithm="sha256"):
    """The digest of ``path``; ``ValueError`` when ``expected`` is given and
    differs."""
    digest = file_digest(path, algorithm)
    if expected and digest != expected:
        raise ValueError("%s has %s %s but %s was expected; refusing to use "
                         "it (delete it to download it again)"
                         % (path, algorithm, digest, expected))
    return digest


def fetch(spec, root):
    """Download (if needed) the descriptions, the data and the splits of
    ``spec`` into ``root/raw/<name>`` and verify them. Returns a dictionary
    with the paths, the descriptions and the digests."""
    raw = Path(root) / "raw" / spec.name
    task = describe_task(read_json(spec.task_url, raw / "task.json"))
    if task["data_id"] != spec.data_id:
        raise ValueError("task %d uses dataset %d, not %d"
                         % (spec.task_id, task["data_id"], spec.data_id))
    description = read_json(spec.data_url,
                            raw / "data.json")["data_set_description"]
    if str(description.get("format", "arff")).lower() != "arff":
        raise ValueError("dataset %d is not ARFF (%s)"
                         % (spec.data_id, description.get("format")))
    try:
        quality = qualities(read_json(spec.qualities_url,
                                      raw / "qualities.json"))
    except (OSError, ValueError) as error:
        print("%s: no qualities (%s)" % (spec.name, error), file=sys.stderr)
        quality = {}
    data = cached(description["url"], raw / "data.arff")
    md5 = check_digest(data, spec.md5, "md5")
    published = description.get("md5_checksum")
    if published and published != md5:
        raise ValueError("%s has md5 %s but OpenML publishes %s"
                         % (data, md5, published))
    splits = cached(task["splits_url"], raw / "splits.arff")
    return {"data": data, "splits": splits, "task": task,
            "description": description, "qualities": quality, "md5": md5,
            "url": description["url"],
            "sha256": check_digest(data, spec.sha256_data),
            "sha256_splits": check_digest(splits, spec.sha256_splits)}


# -- ARFF ------------------------------------------------------------------

def split_fields(line):
    """Fields of an ARFF line separated by commas, with ``'`` or ``"``
    quotes and backslash escapes inside quotes. A field is returned as
    ``(text, quoted)``."""
    if "'" not in line and '"' not in line:
        return [(f.strip(), False) for f in line.split(",")]
    fields, i, n = [], 0, len(line)
    while i <= n:
        while i < n and line[i] in " \t":
            i += 1
        if i < n and line[i] in "'\"":
            quote, i, chars = line[i], i + 1, []
            while i < n and line[i] != quote:
                if line[i] == "\\" and i + 1 < n:
                    i += 1
                chars.append(line[i])
                i += 1
            if i >= n:
                raise ValueError("unterminated quote in %r" % line[:80])
            i += 1
            while i < n and line[i] in " \t":
                i += 1
            if i < n and line[i] != ",":
                raise ValueError("text after a quoted value in %r"
                                 % line[:80])
            fields.append(("".join(chars), True))
        else:
            end = line.find(",", i)
            end = n if end == -1 else end
            fields.append((line[i:end].strip(), False))
            i = end
        i += 1
    return fields


def _unquote(text):
    text = text.strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "'\"":
        return text[1:-1]
    return text


def parse_attribute(line):
    """``(name, kind)`` of an ``@attribute`` line, with ``kind`` one of
    ``"numeric"``, ``"string"`` or the list of the nominal values."""
    rest = line.strip()[len("@attribute"):].strip()
    if rest[:1] in "'\"":
        end = rest.index(rest[0], 1)
        name, rest = rest[1:end], rest[end + 1:].strip()
    else:
        parts = rest.split(None, 1)
        name, rest = parts[0], parts[1] if len(parts) > 1 else ""
    lower = rest.lower()
    if rest.startswith("{"):
        inner = rest[1:rest.rindex("}")]
        return name, [text for text, _ in split_fields(inner)]
    if lower in ("numeric", "real", "integer"):
        return name, "numeric"
    if lower == "string" or lower.startswith("date"):
        return name, "string"
    raise ValueError("unsupported ARFF type %r of %r" % (rest, name))


def read_arff(path):
    """``(relation, attributes, rows)`` of a dense ARFF file: ``attributes``
    is a list of ``(name, kind)`` (see :func:`parse_attribute`) and each row
    a list of strings, ``None`` for a missing value (``?``)."""
    relation, attributes, rows, in_data = None, [], [], False
    with open(path, encoding="utf8", errors="replace") as fpt:
        for number, line in enumerate(fpt, 1):
            line = line.strip()
            if not line or line.startswith("%"):
                continue
            if not in_data:
                lower = line.lower()
                if lower.startswith("@relation"):
                    relation = _unquote(line[len("@relation"):])
                elif lower.startswith("@attribute"):
                    attributes.append(parse_attribute(line))
                elif lower.startswith("@data"):
                    in_data = True
                continue
            if line.startswith("{"):
                raise ValueError("%s: sparse ARFF is not supported (line %d)"
                                 % (path, number))
            fields = split_fields(line)
            if len(fields) != len(attributes):
                raise ValueError("%s: line %d has %d values, %d attributes"
                                 % (path, number, len(fields),
                                    len(attributes)))
            rows.append([None if (t == "?" and not q) else t
                         for t, q in fields])
    if not in_data:
        raise ValueError("%s has no @data section" % path)
    return relation, attributes, rows


# -- columns and splits ----------------------------------------------------

def _number(value, name):
    try:
        number = float(value)
    except ValueError:
        raise ValueError("column %r: %r is not a number" % (name, value))
    return number


def encode(attributes, rows, target, drop=()):
    """Variables and target of a parsed ARFF file. Returns ``X``, ``y``, the
    names of the variables and the boolean mask of the categorical ones."""
    names = [name for name, _ in attributes]
    if target not in names:
        raise ValueError("the target %r is not an attribute" % target)
    t = names.index(target)
    if attributes[t][1] != "numeric":
        raise ValueError("the target %r is not numeric" % target)
    y = np.array([np.nan if row[t] is None else _number(row[t], target)
                  for row in rows], dtype=np.float64)
    if not np.isfinite(y).all():
        raise ValueError("the target %r has %d missing or infinite values"
                         % (target, int((~np.isfinite(y)).sum())))
    drop = set(drop) | {target}
    keep = [j for j, name in enumerate(names) if name not in drop]
    X = np.empty((len(rows), len(keep)), dtype=np.float64)
    categorical = np.zeros(len(keep), dtype=bool)
    for k, j in enumerate(keep):
        name, kind = attributes[j]
        column = [row[j] for row in rows]
        if kind == "numeric":
            X[:, k] = [np.nan if v is None else _number(v, name)
                       for v in column]
        else:
            categorical[k] = True
            column = ["?" if v is None else v for v in column]
            codes = {v: i for i, v in enumerate(sorted(set(column)))}
            X[:, k] = [codes[v] for v in column]
    return X, y, [names[j] for j in keep], categorical


def read_splits(path, n_examples):
    """``test_fold`` (``int16``, ``(n_repeats, n_examples)``) of a splits
    ARFF file, plus the numbers of repeats and folds. Every TRAIN part must
    be exactly the complement of the TEST part of its fold, and in a
    cross-validation every example is a test example once per repeat."""
    _, attributes, rows = read_arff(path)
    names = [name for name, _ in attributes]
    for key in ("type", "rowid", "repeat", "fold"):
        if key not in names:
            raise ValueError("%s has no column %r" % (path, key))
    col = {key: names.index(key) for key in ("type", "rowid", "repeat",
                                             "fold")}
    is_test = np.array([row[col["type"]] == "TEST" for row in rows])
    rowid, repeat, fold = (np.array([int(float(row[col[k]])) for row in rows],
                                    dtype=np.int64)
                           for k in ("rowid", "repeat", "fold"))
    if len(rows) == 0:
        raise ValueError("%s has no rows" % path)
    if rowid.min() < 0 or rowid.max() >= n_examples:
        raise ValueError("%s: row ids from %d to %d, but there are %d "
                         "examples" % (path, rowid.min(), rowid.max(),
                                       n_examples))
    n_repeats, n_folds = int(repeat.max()) + 1, int(fold.max()) + 1
    test_fold = np.full((n_repeats, n_examples), -1, dtype=np.int16)
    for r in range(n_repeats):
        for f in range(n_folds):
            part = (repeat == r) & (fold == f)
            test, train = rowid[part & is_test], rowid[part & ~is_test]
            count = np.bincount(np.concatenate([test, train]),
                                minlength=n_examples)
            if len(test) == 0 or (count != 1).any():
                raise ValueError(
                    "%s: in repeat %d, fold %d the TRAIN rows are not the "
                    "complement of the TEST rows" % (path, r, f))
            if n_folds > 1 and (test_fold[r, test] != -1).any():
                raise ValueError("%s: in repeat %d an example is a test "
                                 "example in two folds" % (path, r))
            test_fold[r, test] = f
        if n_folds > 1 and (test_fold[r] == -1).any():
            raise ValueError("%s: in repeat %d some examples are never "
                             "test examples" % (path, r))
    return test_fold, n_repeats, n_folds


def split(data, repeat, fold):
    """``X_train, X_test, y_train, y_test`` of a fold of a prepared dataset
    (the ``.npz`` loaded with ``numpy.load`` or a dictionary): the test rows
    are those with ``test_fold[repeat] == fold`` and the training rows the
    others, in the order of the data. Each missing value is replaced by the
    median of the training rows of its column (0 if all of them are
    missing)."""
    X = np.asarray(data["X"], dtype=np.float64)
    y = np.asarray(data["y"], dtype=np.float64)
    folds = np.asarray(data["test_fold"])[repeat]
    test = folds == fold
    if not test.any():
        raise ValueError("fold %d of repeat %d has no test examples"
                         % (fold, repeat))
    X_train, X_test = X[~test].copy(), X[test].copy()
    missing = np.isnan(X_train)
    if missing.any() or np.isnan(X_test).any():
        for j in range(X.shape[1]):
            known = X_train[~missing[:, j], j]
            value = float(np.median(known)) if len(known) else 0.0
            X_train[missing[:, j], j] = value
            X_test[np.isnan(X_test[:, j]), j] = value
    return X_train, X_test, y[~test].copy(), y[test].copy()


# -- preparation -----------------------------------------------------------

def load_dataset(spec, fetched):
    """Prepared arrays of a dataset and the facts the manifest needs."""
    _, attributes, rows = read_arff(fetched["data"])
    description = fetched["description"]
    task = fetched["task"]
    published = (as_list(description.get("ignore_attribute"))
                 + as_list(description.get("row_id_attribute")))
    drop = list(published)
    extra = [name for name in spec.ignore if name not in drop]
    drop = drop + extra
    names = [name for name, _ in attributes]
    unknown = [name for name in drop if name not in names]
    target = task["target"]
    X, y, feature_names, categorical = encode(attributes, rows, target, drop)
    test_fold, n_repeats, n_folds = read_splits(fetched["splits"], len(rows))
    arrays = {"X": X, "y": y,
              "feature_names": np.array(feature_names, dtype=str),
              "categorical": categorical, "test_fold": test_fold,
              "task_id": np.array(spec.task_id),
              "estimation_procedure": np.array(
                  procedure_name(task, n_repeats, n_folds))}
    # OpenML's NumberOfFeatures counts the attributes but the ignored ones
    facts = {"n_attributes":
             len(attributes) - len({n for n in published if n in names}),
             "unknown_drop": unknown, "extra_drop": extra,
             "n_repeats": n_repeats, "n_folds": n_folds, "target": target,
             "default_target": description.get("default_target_attribute")}
    return arrays, facts


def procedure_name(task, n_repeats, n_folds):
    "The estimation procedure as text, e.g. ``crossvalidation 1x10``"
    return "%s %dx%d" % (task["type"], n_repeats, n_folds)


def check_arrays(arrays):
    "The invariants of a prepared dataset"
    X, y = arrays["X"], arrays["y"]
    assert X.dtype == np.float64 and X.ndim == 2
    assert y.dtype == np.float64 and y.ndim == 1 and len(y) == len(X)
    assert np.isfinite(y).all()
    assert not np.isinf(X).any()
    assert arrays["test_fold"].dtype == np.int16
    assert arrays["test_fold"].shape[1] == len(y)
    assert len(arrays["feature_names"]) == X.shape[1]
    assert len(arrays["categorical"]) == X.shape[1]


def manifest_entry(spec, arrays, facts, fetched):
    "The manifest entry of a prepared dataset"
    X, y = arrays["X"], arrays["y"]
    entry = {
        "name": spec.name, "task_id": spec.task_id, "data_id": spec.data_id,
        "url": fetched["url"], "md5": fetched["md5"],
        "sha256": fetched["sha256"],
        "sha256_splits": fetched["sha256_splits"],
        "n_examples": int(X.shape[0]), "n_variables": int(X.shape[1]),
        "n_categorical": int(arrays["categorical"].sum()),
        "n_missing": int(np.isnan(X).sum()),
        "target": facts["target"],
        "estimation_procedure": str(arrays["estimation_procedure"]),
        "n_repeats": facts["n_repeats"], "n_folds": facts["n_folds"],
        "y_mean": float(y.mean()), "y_std": float(y.std()),
    }
    differences = []
    quality = fetched["qualities"]
    published = quality.get("NumberOfInstances")
    if published is not None and int(published) != entry["n_examples"]:
        differences.append("%d examples against NumberOfInstances %d"
                           % (entry["n_examples"], int(published)))
    published = quality.get("NumberOfFeatures")
    if published is not None and int(published) != facts["n_attributes"]:
        differences.append("%d attributes against NumberOfFeatures %d"
                           % (facts["n_attributes"], int(published)))
    if facts["target"] != spec.target:
        differences.append("the task's target is %r, the specification "
                           "says %r" % (facts["target"], spec.target))
    default = facts["default_target"]
    if default and default != facts["target"]:
        differences.append("the default target attribute is %r; the task's "
                           "%r is used" % (default, facts["target"]))
    if facts["unknown_drop"]:
        differences.append("ignored attributes that are not in the file: %s"
                           % ", ".join(facts["unknown_drop"]))
    if facts.get("extra_drop"):
        differences.append("also ignored (not in OpenML's list): %s"
                           % ", ".join(facts["extra_drop"]))
    entry["differences"] = differences
    return entry


def save_npz(path, arrays):
    "Write the prepared dataset atomically"
    atomic_write(path, lambda fpt: np.savez_compressed(fpt, **arrays))


def read_manifest(root):
    "Entries of the manifest by name ({} if there is none)"
    path = Path(root) / "data" / "manifest.json"
    if not path.exists():
        return {}
    with open(path) as fpt:
        return {entry["name"]: entry for entry in json.load(fpt)}


def write_manifest(root, entries):
    "Rewrite the manifest atomically, in the order of ``SPECS``"
    order = {spec.name: i for i, spec in enumerate(SPECS)}
    ordered = sorted(entries.values(),
                     key=lambda e: order.get(e["name"], len(order)))
    text = json.dumps(ordered, indent=2).encode("utf8")
    atomic_write(Path(root) / "data" / "manifest.json",
                 lambda fpt: fpt.write(text + b"\n"))


def prepare(spec, root, force=False):
    """Prepare one dataset and return its manifest entry (``None`` when it was
    already done and ``force`` is false)."""
    root = Path(root)
    npz = root / "data" / (spec.name + ".npz")
    done = read_manifest(root).get(spec.name)
    if not force and npz.exists() and done and "error" not in done:
        return None
    fetched = fetch(spec, root)
    arrays, facts = load_dataset(spec, fetched)
    check_arrays(arrays)
    entry = manifest_entry(spec, arrays, facts, fetched)
    save_npz(npz, arrays)
    return entry


def run(specs, root, force=False):
    "Prepare every dataset of ``specs``; returns the names that failed"
    entries = read_manifest(root)
    failed = []
    for spec in specs:
        try:
            entry = prepare(spec, root, force)
        except Exception as error:  # one dataset must not stop the others
            print("%s: FAILED: %s: %s" % (spec.name, type(error).__name__,
                                          error), file=sys.stderr)
            entries[spec.name] = {"name": spec.name,
                                  "error": "%s: %s" % (type(error).__name__,
                                                       error)}
            failed.append(spec.name)
        else:
            if entry is None:
                print("%s: already prepared" % spec.name)
                continue
            entries[spec.name] = entry
            print("%s: %d examples, %d variables, %s%s"
                  % (spec.name, entry["n_examples"], entry["n_variables"],
                     entry["estimation_procedure"],
                     " (differs)" if entry["differences"] else ""))
        write_manifest(root, entries)
    return failed


def markdown_table(entries):
    "The manifest as a Markdown table"
    lines = ["| dataset | task | examples | variables | categorical | missing "
             "| splits | y mean | y std | differences |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for entry in entries:
        if "error" in entry:
            lines.append("| %s | | | | | | | | | error: %s |"
                         % (entry["name"], entry["error"]))
            continue
        lines.append("| %s | %d | %d | %d | %d | %d | %s | %.4g | %.4g | %s |"
                     % (entry["name"], entry["task_id"], entry["n_examples"],
                        entry["n_variables"], entry["n_categorical"],
                        entry["n_missing"], entry["estimation_procedure"],
                        entry["y_mean"], entry["y_std"],
                        "; ".join(entry["differences"])))
    return "\n".join(lines)


def check_suite(study=STUDY, root=None):
    """Differences between ``SPECS`` and the OpenML study (network); nothing
    is changed. Returns a list of strings."""
    request = urllib.request.Request("%s/study/%d" % (API, study),
                                     headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=120) as response:
        document = json.load(response)["study"]
    return compare_suite(document)


def compare_suite(study):
    "Differences between ``SPECS`` and a ``study/<id>`` document"
    tasks = {int(t) for t in as_list(study["tasks"]["task_id"])}
    data = {int(d) for d in as_list(study["data"]["data_id"])}
    pinned_tasks = {s.task_id for s in SPECS}
    pinned_data = {s.data_id for s in SPECS}
    out = []
    for t in sorted(tasks - pinned_tasks):
        out.append("task %d is in the study but not in SPECS" % t)
    for t in sorted(pinned_tasks - tasks):
        out.append("task %d is in SPECS but not in the study" % t)
    for d in sorted(data - pinned_data):
        out.append("dataset %d is in the study but not in SPECS" % d)
    for d in sorted(pinned_data - data):
        out.append("dataset %d is in SPECS but not in the study" % d)
    return out


def main(argv=None):
    "Command line; returns the exit status"
    parser = argparse.ArgumentParser(
        description="Download and prepare the regression suite OpenML-CTR23 "
                    "(OpenML study %d) with the splits of its tasks." % STUDY)
    parser.add_argument("--datasets", nargs="+", metavar="NAME",
                        help="only these datasets (default: the whole suite)")
    parser.add_argument("--list", action="store_true",
                        help="print the manifest as a Markdown table")
    parser.add_argument("--force", action="store_true",
                        help="prepare again even if the .npz exists")
    parser.add_argument("--check-suite", action="store_true",
                        help="compare the pinned tasks with the OpenML study "
                             "(network) and change nothing")
    parser.add_argument("--root", default=None,
                        help="experiments directory (default: $%s or "
                             "<repository>/experiments); the files go to its "
                             "subdirectory %s" % (ENV_ROOT, SUBDIR))
    args = parser.parse_args(argv)
    root = resolve_root(args.root)
    names = [spec.name for spec in SPECS]
    selected = args.datasets or names
    unknown = [n for n in selected if n not in names]
    if unknown:
        parser.error("unknown datasets: %s" % ", ".join(unknown))
    if args.check_suite:
        differences = check_suite()
        print("\n".join(differences) if differences else
              "SPECS agrees with OpenML study %d (%d tasks)"
              % (STUDY, len(SPECS)))
        return 1 if differences else 0
    if args.list:
        entries = read_manifest(root)
        print(markdown_table([entries[n] for n in selected if n in entries]))
        return 0
    failed = run([s for s in SPECS if s.name in selected], root, args.force)
    if failed:
        print("failed: %s" % ", ".join(failed), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
