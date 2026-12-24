#!/usr/bin/env python3
"""The values the SGLang Dockerfile builds with, read from compat/rocm.yaml.

The SGLang equivalent of rocm.py, which stays vLLM's. This file sits next to rocm.py, reuses what
rocm.py reads compat/ with, and holds what differs for SGLang.

The Dockerfile (docker/sglang.ubuntu.amd.Dockerfile) spells out every command; this only decides what
those commands install. It runs once, early in the build, and writes plain shell variables
(/opt/mad/rocm.env) that the step reads: <PREFIX>_REQUIREMENT for a pip requirement (with
<PREFIX>_PACKAGE / <PREFIX>_VERSION when it pins one version), <PREFIX>_URL for a wheel. A component
left out has none of them, and its step keeps what the base ships. Nobody runs this to build or launch
anything (docs/images.md).

compat/rocm.yaml lists each ROCm release as its own file (compat/rocm-<rocm>.yaml; load_matrix reads
them as one). An SGLang image (frameworks.sglang.images.<name> of its release's file) is its base, by
digest, its Python, and the GPUs it is built for (`gpus`). SGLang builds its image from commits
(SGLang, AITER, Mooncake, TileLang, ...), so there is no file to record: an SGLang image has no
`wheels`, and it builds only on its own base. What the build adds to it are its release's `components`
(frameworks.sglang.components: typer, pytorch-fid, pillow, what the benchmark scripts need besides
SGLang). The stack is the image IMAGE names, else the one whose own base BASE_DOCKER is (an SGLang
image names its stack).

Which build of each component, highest first:
  1. a build argument (TYPER=, PYTORCH_FID=, PILLOW=): a build key from compat/rocm.yaml components,
     a pip requirement, a URL (a wheel), or `none`;
  2. the named image, after the images it extends: its `components` (build keys);
  3. the release's defaults (compat/rocm-<rocm>.yaml frameworks.sglang.components).

Whether the build is verified: built on its image's own base, for a GPU of its `gpus`, with no build
argument replacing a component, and `verified` has an entry for the image; the end of the build
(rocm_sglang.py verify) checks the image holds its Python.

  rocm_sglang.py resolve [--rocm R] [--gfx G] [--image NAME] [--base IMAGE] [--set PREFIX=VALUE ...] --out DIR
                                  (in the build) write DIR/rocm.env, DIR/verified.json,
                                  DIR/pip-constraints.txt, DIR/checks.sh
  rocm_sglang.py check            (offline) the Dockerfile, cards, releases and verified list agree; each
                                  image says its base (by digest) and its GPUs, and records no wheels
  rocm_sglang.py add-image --rocm R --name sglang-X.Y.Z-mi35x --base IMAGE@sha256:... --python X.Y --gpus gfx950
                                  a new SGLang image under release R (its file, added when new): its
                                  base, its Python and its GPUs; not verified
  rocm_sglang.py verify --out DIR (at the end of the build) whether the image holds its stack
  rocm_sglang.py stack --image NAME [--base IMAGE] [--evidence TEXT]
                                  (in an image: an SGLang image, or one MAD built) whether it holds
                                  its image's stack; prints its verified entry, or the differences
"""

# Only the standard library is imported here, because this runs early in an image build. PyYAML is
# imported by the functions that read compat/.

import argparse
import importlib.util
import json
import os
import re
import shlex
import sys

# The directory of this file is put on the import path, so that its sibling rocm.py is found from any
# working directory.

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import rocm as rocm_module  # noqa: E402
from rocm import MAD, MATRIX, RocmError, load_matrix  # noqa: E402

FRAMEWORK = "sglang"

# The framework's Dockerfile; a card builds it with "dockerfile": "../../docker/sglang".

DOCKERFILE = "docker/sglang.ubuntu.amd.Dockerfile"

# What the Dockerfile has a step for: the component, its build argument (the prefix of its
# variables), and the kinds of build its step installs. These are what the benchmark scripts need
# besides SGLang, which its image ships whole. A build of another kind, or a component with no
# step, is refused: no step would install it.

COMPONENTS = {
    "typer": ("TYPER", ("requirement", "url")),
    "pytorch-fid": ("PYTORCH_FID", ("requirement", "url")),
    "pillow": ("PILLOW", ("requirement", "url")),
}


def supports(layers):
    """Overview: reads what an SGLang image supports from its entries: its Python, and the GPUs it
    says it is built for (an SGLang image records no rocm-sdk-device-* wheel to read them from).

    Input parameters:
        layers: the entries of one image, parent first (the images it extends, then the image), list of dict
            python: the Python of the image (X.Y), str
            gpus: the GPUs the image is built for (gfx942, gfx950, ...), list of str
            ...

    Output parameters:
        python_version: the Python of the last entry that says one, None when no entry does, str
        gpu_names: the GPUs of the last entry that says them, empty when no entry does, list of str
    """
    python_version = rocm_module.supports(layers)[0]
    gpu_names = next(([str(gpu_name) for gpu_name in layer["gpus"]] for layer in reversed(layers) if layer.get("gpus")), [])
    return python_version, gpu_names


def image_problems(layer):
    """Overview: lists what is wrong with one SGLang image of compat/rocm-<rocm>.yaml, for `check`
    and `add_image`: an SGLang image says the GPUs it is built for and records no wheels.

    Input parameters:
        layer: one image (frameworks.sglang.images.<name>), dict
            gpus: the GPUs the image is built for (gfx942, gfx950, ...), list of str
            wheels: the packages an image records; an SGLang image has none, list
            ...

    Output parameters:
        problems: one sentence per problem, empty when the image is valid, list of str
    """

    # The GPUs must be stated because there are no device wheels to derive them from, and recorded
    # wheels are refused because no step would install them.

    problems = []
    gpu_names = (layer or {}).get("gpus")
    if not isinstance(gpu_names, list) or not gpu_names or not all(re.fullmatch(r"gfx[0-9a-z]+", str(gpu_name)) for gpu_name in gpu_names):
        problems.append(f"gpus {gpu_names!r} is not a list of GPUs ([gfx942], [gfx950], ...): an SGLang image says the GPUs it is built for")
    if (layer or {}).get("wheels"):
        problems.append("it records wheels, but an SGLang image is built from commits: no step of the sglang Dockerfile installs a wheel")
    return problems


# ------------------------------------------------------------------------------------- selection
def select(matrix, rocm, gfx, base=None, overrides=None, image=None, base_has_framework=False):
    """Overview: decides what a build of the SGLang Dockerfile installs: the image the base (or IMAGE)
    names, the build of each component (the release's, then the image's, then the build arguments),
    and whether a run recorded in `verified` covers this selection.

    Input parameters:
        matrix: compat/rocm.yaml with each release read from its own file (load_matrix), dict
            releases: each ROCm release, with `frameworks.sglang` (`components`, `images`), dict
            components: the builds a release or an image names by key, dict
            verified: what is known to work ({rocm, framework, image, evidence} each), list of dict
        rocm: the ROCm release the image is recorded under (10.0), str
        gfx: the GPU the image is built for (gfx950), "" when the build names none, str
        base: BASE_DOCKER of the build, by digest or by tag; None builds on the image's own base, str or None
        overrides: the build arguments, by prefix (TYPER, PYTORCH_FID, PILLOW); an empty value is no override, dict or None
        image: IMAGE of the build, a named image of the release; None lets the base pick it, str or None
        base_has_framework: whether the base already holds SGLang (resolve looks inside the base), bool

    Output parameters:
        selection: what the build installs, dict
            framework: FRAMEWORK, str
            rocm: the ROCm release, str
            gfx: the GPU the image is built for, "" when none is named, str
            image: the named image; None for a base that builds as it ships, str or None
            base: the base the build is on, str
            components: each component as (label, build entry); the entry is None for one left out, dict
            extras: `pip_constraints`, `build_env` and `checks` of the layers, added up, dict
            overridden: what makes this another stack than the image's (build arguments, a base as it ships), list of str
            verified: the `verified` entry that covers this selection, None when none does, dict or None
            expect: what a verified build holds ({"python": X.Y}), None when not verified, dict or None
    """
    framework_release = rocm_module.defaults(matrix, FRAMEWORK, rocm)
    images = framework_release.get("images") or {}

    # The stack is the image IMAGE names, else the image whose own base this is (an SGLang image
    # names its stack).

    if not image and base:
        images_of_base = [image_name for image_name, layer in images.items() if rocm_module._name(base) == rocm_module._name((layer or {}).get("base"))]
        image = images_of_base[0] if len(images_of_base) == 1 else None

    # A base no image names, that holds SGLang (a newer release, a build for one model), builds as it
    # ships: only the release's components install, and it is not verified. A base without SGLang
    # needs the stack named.

    shipped = bool(not image and base and base_has_framework)
    if not image and not shipped:
        raise RocmError((f"BASE_DOCKER {base} is no image of release {rocm}'s {FRAMEWORK} and holds no {FRAMEWORK}; " if base else "")
                        + f"name the stack with IMAGE=<{'|'.join(images) or 'an image'}> (images: {', '.join(images) or 'none'})")

    # The layers, lowest first: the release, then the named image (after the images it extends).

    layers = [{"components": framework_release.get("components") or {}}] if shipped else [framework_release]
    layers += [layer for _, layer in rocm_module.named_image(framework_release, image, rocm, FRAMEWORK)] if image else []
    python_version, gpu_names = supports(layers)

    # The build of each component: the last layer that names it wins, and each key is a build of
    # compat/rocm.yaml `components` (null leaves the component out).

    builds = matrix.get("components") or {}
    build_keys, chosen, notes = {}, {}, []
    for layer in layers:
        build_keys.update(layer.get("components") or {})
    for component, build_key in build_keys.items():
        if component not in COMPONENTS or (build_key is not None and build_key not in (builds.get(component) or {})):
            raise RocmError(f"{component} {build_key}: not a build in compat/rocm.yaml components that the {FRAMEWORK} Dockerfile has a step for")
        chosen[component] = ("none", None) if build_key is None else (build_key, builds[component][build_key])

    # A build argument replaces one component: a build key, a pip requirement, a wheel URL, or `none`.

    components_by_prefix = {prefix: component for component, (prefix, _) in COMPONENTS.items()}
    for prefix, value in (overrides or {}).items():
        if not (value and value.strip()):
            continue
        if prefix not in components_by_prefix:
            raise RocmError(f"{prefix}: not a build argument of the {FRAMEWORK} Dockerfile ({', '.join(sorted(components_by_prefix))})")
        component = components_by_prefix[prefix]
        entry, label = rocm_module._override(builds.get(component) or {}, value)
        chosen[component] = (label, entry)
        notes.append(f"{prefix}={label} (build argument)")
    for component, (label, entry) in chosen.items():
        if entry is not None and rocm_module.kind(entry) not in COMPONENTS[component][1]:
            raise RocmError(f"{component} {label}: a {rocm_module.kind(entry)} build; the Dockerfile's step installs {' or '.join(COMPONENTS[component][1])}")

    # An SGLang image records no wheels, so there is nothing to install it from on another base (a
    # plain OS, another SGLang image): it builds only on its own.

    own_base = base if shipped else next((layer["base"] for layer in reversed(layers) if layer.get("base")), None)
    if shipped:
        notes.append(f"base {base} as it ships (no image of release {rocm} names it)")
    elif base and rocm_module._name(base) != rocm_module._name(own_base):
        raise RocmError(f"IMAGE={image} is {own_base}, but BASE_DOCKER is {base}: an SGLang image records no wheels (it is built "
                        f"from commits), so it builds only on its own base: pass BASE_DOCKER={own_base}")

    # A build argument, or a base as it ships, makes another stack: not verified. Otherwise the entry
    # of this image, when the GPU is one the image is built for. What a verified build holds is the
    # image's Python, confirmed at the end of the build (verify); the digest of its base pins the rest.

    verified, expect = None, None
    if not notes and (not gfx or gfx in gpu_names):
        image_key = (str(rocm), FRAMEWORK, image)
        verified = next((entry for entry in matrix.get("verified") or [] if (str(entry.get("rocm")), entry.get("framework"), entry.get("image")) == image_key), None)
        expect = {"python": python_version} if verified else None

    # pip constraints, build env and checks add up, in the layers' order.

    extras = {"pip_constraints": [], "build_env": {}, "checks": []}
    for layer in layers:
        extras["pip_constraints"] += [constraint for constraint in layer.get("pip_constraints") or [] if constraint not in extras["pip_constraints"]]
        extras["build_env"].update(layer.get("build_env") or {})
        extras["checks"] += list(layer.get("checks") or [])
    return {"framework": FRAMEWORK, "rocm": str(rocm), "gfx": gfx, "image": image or None, "base": base or own_base, "components": chosen,
            "extras": extras, "overridden": notes, "verified": verified, "expect": expect}


# ------------------------------------------------------------------------------------- the values
def variables(selection):
    """Overview: lists the shell variables the Dockerfile's component step reads, in the order of
    COMPONENTS, then the build environment of the selection.

    Input parameters:
        selection: what the build installs (select), dict
            components: each component as (label, build entry); the entry is None for one left out, dict
            extras: `build_env` holds the environment of the build steps, dict
            ...

    Output parameters:
        shell_variables: (name, value) pairs: <PREFIX>_BUILD, then <PREFIX>_URL, or <PREFIX>_REQUIREMENT
            with <PREFIX>_PACKAGE and <PREFIX>_VERSION when the requirement pins one version, list of tuple
    """

    # These names are the interface between this script and the Dockerfile step. A component that is
    # left out gets only its _BUILD label, so its step keeps what the base ships.

    shell_variables = []
    for component, (prefix, _) in COMPONENTS.items():
        if component not in selection["components"]:
            continue
        label, entry = selection["components"][component]
        shell_variables.append((f"{prefix}_BUILD", label))
        if entry is None:
            continue
        if entry.get("url"):
            shell_variables.append((f"{prefix}_URL", entry["url"]))
            continue
        requirement = entry["requirement"]
        shell_variables.append((f"{prefix}_REQUIREMENT", requirement))

        # A requirement that pins one version (typer==0.17.4) also gives its package and its version:
        # `write` constrains every later install to it.

        package_name, separator, version = requirement.partition("==")
        if separator and not any(character in version for character in "<>=!~,;"):
            shell_variables += [(f"{prefix}_PACKAGE", package_name.split("[")[0].strip()), (f"{prefix}_VERSION", version.strip())]
    return shell_variables + [(name, str(value)) for name, value in selection["extras"]["build_env"].items()]


def write(selection, output_directory):
    """Overview: writes the files the Dockerfile reads during the build: the shell variables of the
    selection, what its verified entry expects, the pip constraints and the checks.

    Input parameters:
        selection: what the build installs (select), dict
            rocm: the ROCm release, str
            gfx: the GPU the image is built for, "" when none is named, str
            image: the named image, None for a base that builds as it ships, str or None
            base: the base the build is on, str
            extras: `pip_constraints` and `checks` of the layers, dict
            verified: the `verified` entry that covers the selection, dict or None
            expect: what a verified build holds, dict or None
            ...
        output_directory: where the files go (/opt/mad in the build), created when missing, str

    Output parameters:
        environment_text: the text of rocm.env (a header that says the image, the base and whether the
            selection is verified, then one `export` per shell variable), which the build prints, str
    """

    # Gather the values shared by several of the files, so that they all describe the same selection.

    os.makedirs(output_directory, exist_ok=True)
    shell_variables = variables(selection)
    values_by_name = dict(shell_variables)
    extras = selection["extras"]

    # A component pinned to one version constrains every later install too, after the constraints of
    # the layers, so no dependency swaps it for another build.

    pinned = [f"{values_by_name[f'{prefix}_PACKAGE']}=={values_by_name[f'{prefix}_VERSION']}" for prefix, _ in COMPONENTS.values() if f"{prefix}_PACKAGE" in values_by_name]
    constraints = extras["pip_constraints"] + [constraint for constraint in pinned if constraint not in extras["pip_constraints"]]
    status_line = rocm_module.status(selection)
    environment_lines = [f"# {FRAMEWORK} on ROCm {selection['rocm']} for {selection['gfx'] or 'any GPU'}" + (f", IMAGE={selection['image']}" if selection["image"] else ""),
                         f"# base {selection['base']}", f"# {status_line}"]
    environment_lines += [f"export {name}={shlex.quote(value)}" for name, value in shell_variables]
    files = {"rocm.env": "\n".join(environment_lines) + "\n",
             "verified.json": json.dumps({"entry": selection["verified"], "expect": selection["expect"], "status": status_line}, indent=1) + "\n",
             "pip-constraints.txt": "".join(f"{constraint}\n" for constraint in constraints),
             "checks.sh": "set -eo pipefail\n" + "".join(f"{check_command}\n" for check_command in extras["checks"])}
    for file_name, text in files.items():
        with open(os.path.join(output_directory, file_name), "w") as output_file:
            output_file.write(text)
    return files["rocm.env"]


# ------------------------------------------------------------------------------------- offline check
def check(matrix, root=MAD):
    """Overview: lists where the SGLang Dockerfile, the SGLang cards, the SGLang images of compat/ and
    the SGLang entries of `verified` disagree. The images and entries of another framework are left to
    that framework's own check (rocm.py check for vLLM).

    Input parameters:
        matrix: compat/rocm.yaml with each release read from its own file (load_matrix), dict
            releases: each ROCm release, with `frameworks.sglang` (`components`, `images`), dict
            components: the builds a release or an image names by key, dict
            verified: what is known to work ({rocm, framework, image, evidence} each), list of dict
        root: the MAD checkout whose compat/rocm.yaml layout, docker/sglang.ubuntu.amd.Dockerfile and
            scripts/**/models.json are checked, str

    Output parameters:
        problems: one sentence per disagreement, empty when everything agrees, list of str
    """
    problems = rocm_module.layout(os.path.join(root, "compat", "rocm.yaml"))
    builds = matrix.get("components") or {}
    release_of_image, release_of_base = {}, {}

    # Every release that has SGLang: each component names a build its step installs, and each image
    # has a name and a base of its own (pinned by digest), says its GPUs and records no wheels.

    for rocm, release in (matrix.get("releases") or {}).items():
        framework_release = ((release or {}).get("frameworks") or {}).get(FRAMEWORK)
        if framework_release is None:
            continue
        images = framework_release.get("images") or {}
        layers = {f"release {rocm} {FRAMEWORK}": framework_release}
        layers.update({f"release {rocm} {FRAMEWORK} image {image_name}": layer or {} for image_name, layer in images.items()})
        for where, layer in layers.items():
            for component, build_key in (layer.get("components") or {}).items():
                build = (builds.get(component) or {}).get(build_key)
                if component not in COMPONENTS or (build_key is not None and (build is None or rocm_module.kind(build) not in COMPONENTS[component][1])):
                    problems.append(f"{where}: {component} {build_key} is not a build in compat/rocm.yaml components that the {FRAMEWORK} Dockerfile's step installs")
        for image_name, layer in images.items():
            where = f"release {rocm} {FRAMEWORK} image {image_name}"
            image_base = str((layer or {}).get("base") or "")
            problems.extend(f"{where}: {problem}" for problem in image_problems(layer))
            if "@sha256:" not in image_base:
                problems.append(f"{where}: base {image_base or 'none'} is not pinned by digest (@sha256:...)")
            for key, seen, label in ((image_name, release_of_image, "image"), (rocm_module._name(image_base), release_of_base, "base")):
                if key in seen:
                    problems.append(f"{where}: {label} {key} is recorded twice (releases {seen[key]} and {rocm}): once")
                seen[key] = str(rocm)

    # The Dockerfile's default base is an image of compat/ (the build uses it when no card or user
    # passes one), by the same digest, and the Dockerfile declares a build argument per component.

    dockerfile_arguments = rocm_module.dockerfile_args(os.path.join(root, DOCKERFILE))
    default_base = dockerfile_arguments.get("BASE_DOCKER")
    default_rocm = rocm_module.release_for(matrix, FRAMEWORK, base=default_base)
    if not default_rocm:
        problems.append(f"{DOCKERFILE}: no release in compat/rocm.yaml has its default base {default_base}")
    elif default_base not in [(layer or {}).get("base") for layer in (rocm_module.defaults(matrix, FRAMEWORK, default_rocm).get("images") or {}).values()]:
        problems.append(f"{DOCKERFILE}: default base is {default_base}; compat/rocm.yaml release {default_rocm} has no image with exactly that base (its digest)")
    problems += [f"{DOCKERFILE}: no build argument {prefix} (for {component})" for component, (prefix, _) in COMPONENTS.items() if prefix not in dockerfile_arguments]

    # One `verified` entry per SGLang image: which image, and the evidence. What the image supports
    # (its Python, its GPUs) is stated once, in the image.

    verified_images = set()
    for entry in matrix.get("verified") or []:
        if entry.get("framework") != FRAMEWORK:
            continue
        if release_of_image.get(entry.get("image")) != str(entry.get("rocm")) or set(entry) != rocm_module.VERIFIED_KEYS or entry["image"] in verified_images:
            problems.append(f"verified {entry}: one entry per image of its release, with exactly {', '.join(sorted(rocm_module.VERIFIED_KEYS))}")
        verified_images.add(entry.get("image"))

    # Every card that builds the SGLang Dockerfile gives the build its context (compat/ is read
    # there), and its base (its own, else the Dockerfile's default) selects a stack.

    for cards_path, card in rocm_module.cards(root):
        if os.path.basename(card.get("dockerfile") or "") != FRAMEWORK:
            continue
        where = f"{cards_path}: {card.get('name')}"
        build_arguments = card.get("docker_build_arg") or {}
        if card.get("dockercontext") != ".":
            problems.append(f"{where}: needs \"dockercontext\": \".\" (the build reads compat/rocm.yaml)")
        card_base = build_arguments.get("BASE_DOCKER") or default_base
        card_rocm = build_arguments.get("ROCM") or rocm_module.release_for(matrix, FRAMEWORK, base=card_base, image=build_arguments.get("IMAGE")) or default_rocm
        try:
            select(matrix, card_rocm, "", base=card_base, image=build_arguments.get("IMAGE"), base_has_framework=True)
        except RocmError as error:
            problems.append(f"{where}: {error}")
    return problems


# ------------------------------------------------------------------------- a new release, its contents
def add_image(path, rocm, name, base, python, gpus):
    """Overview: records a new SGLang image under ROCm release `rocm`, in the file of that release
    (compat/rocm-<rocm>.yaml, made and listed in compat/rocm.yaml when the release is new): its base,
    its Python and its GPUs. An SGLang image is built from commits, so no wheels are written.

    Input parameters:
        path: compat/rocm.yaml, whose directory holds the file of each release, str
        rocm: the ROCm release the image is built on (10.0), str
        name: the name of the image in compat/ (sglang-1.0.0-mi35x), str
        base: the docker image SGLang ships, by digest (lmsysorg/sglang:v1.0.0-rocm10-mi35x@sha256:...), str
        python: the Python of the image (3.12), str
        gpus: the GPUs the image is built for (gfx950), list of str

    Output parameters:
        release_path: the file of the release that now records the image, str
    """

    # The name and the GPUs are validated before a file is touched, so a refused image leaves compat/
    # unchanged.

    import yaml
    matrix = load_matrix(path)
    releases = matrix.get("releases") or {}
    for recorded_rocm, release in releases.items():
        if name in ((((release or {}).get("frameworks") or {}).get(FRAMEWORK) or {}).get("images") or {}):
            raise RocmError(f"release {recorded_rocm} already has {FRAMEWORK} image {name}")
    problems = image_problems({"gpus": list(gpus)})
    if problems:
        raise RocmError(f"{name}: " + "; ".join(problems))
    is_new_release = not os.path.exists(os.path.join(os.path.dirname(path), rocm_module.release_file(rocm)))
    release_path = rocm_module._ensure_release(path, rocm, FRAMEWORK)
    with open(release_path) as release_file:
        lines = release_file.read().splitlines()
    images_line = rocm_module._find(lines, ["frameworks", FRAMEWORK, "images"])
    padding = " " * (len(lines[images_line]) - len(lines[images_line].lstrip()))

    # A release file made just now has no `components`. What the build adds to every SGLang image
    # (typer, pytorch-fid, pillow) is carried over from the latest release that has SGLang, so an
    # image on a new ROCm release is built with them too.

    component_lines = []
    if is_new_release and any(FRAMEWORK in ((release or {}).get("frameworks") or {}) for release in releases.values()):
        latest_components = rocm_module.defaults(matrix, FRAMEWORK, rocm_module.latest_release(matrix, FRAMEWORK)).get("components") or {}
        component_lines = [f"{padding}components: {{{', '.join(f'{component}: {build_key}' for component, build_key in latest_components.items())}}}"]
    lines[images_line:images_line] = component_lines
    images_end = rocm_module._block_end(lines, images_line + len(component_lines))
    lines[images_end:images_end] = [f"{padding}  {name}:", f"{padding}    base: {base}", f'{padding}    python: "{python}"', f"{padding}    gpus: [{', '.join(gpus)}]"]
    text = "\n".join(lines) + "\n"
    yaml.safe_load(text)
    with open(release_path, "w") as release_file:
        release_file.write(text)
    return release_path


def stack_check(matrix, image, base=None, held_python=None):
    """Overview: compares what this Python environment holds with the stack of an SGLang image. The
    stack of an image without wheels is its Python (the digest of its base pins the rest), and the
    image is built on its own base only.

    Input parameters:
        matrix: compat/rocm.yaml with each release read from its own file (load_matrix), dict
            releases: each ROCm release, with `frameworks.sglang.images`, dict
            ...
        image: the name of the image in compat/ (sglang-0.5.22-mi35x), str
        base: what the environment was built on; None is the image's own base, str or None
        held_python: the Python of the environment (X.Y); None reads the running Python, str or None

    Output parameters:
        rocm: the ROCm release that records the image, str
        differences: one sentence per difference from the image's stack, empty when it holds it, list of str
    """

    # The Python and the base are the only facts recorded for an SGLang image, so they are all that
    # can be compared.

    rocm = rocm_module.release_for(matrix, FRAMEWORK, image=image)
    if not rocm:
        raise RocmError(f"no release in compat/rocm.yaml has {FRAMEWORK} image {image}")
    image_layers = [layer for _, layer in rocm_module.named_image(rocm_module.defaults(matrix, FRAMEWORK, rocm), image, rocm, FRAMEWORK)]
    python_version = supports(image_layers)[0]
    held_python = held_python or "%d.%d" % sys.version_info[:2]
    differences = [f"python {held_python} (its stack: {python_version})"] if str(held_python) != str(python_version) else []
    own_base = rocm_module.own_base(matrix, FRAMEWORK, rocm, image)
    if base and rocm_module._name(base) != rocm_module._name(own_base):
        differences.append(f"built on {base}, not on its own base {own_base} (an SGLang image builds only on its own base)")
    return rocm, differences


# -------------------------------------------------------------------------------------------- main
def main(argv=None):
    """Overview: runs one command of rocm_sglang.py (resolve, check, add-image, verify, stack) and
    prints what that command reports.

    Input parameters:
        argv: the command line after the program name; None reads the command line of the process, list of str or None

    Output parameters:
        exit_status: 0 when the command succeeded, 1 when it reported a problem, int
    """

    # Each command has its own parser. --matrix is available wherever compat/ is read, so a command
    # can run against another copy.

    argument_parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    command_parsers = argument_parser.add_subparsers(dest="command", required=True)
    resolve_parser = command_parsers.add_parser("resolve")
    resolve_parser.add_argument("--matrix", default=MATRIX)
    resolve_parser.add_argument("--rocm", default="", help="the ROCm release (default: the one recording IMAGE or the base)")
    resolve_parser.add_argument("--gfx", default="")
    resolve_parser.add_argument("--image", default="", help="a named image of the release (compat/rocm-<rocm>.yaml)")
    resolve_parser.add_argument("--base", default="")
    resolve_parser.add_argument("--set", action="append", default=[], metavar="PREFIX=VALUE")
    resolve_parser.add_argument("--out", required=True)
    check_parser = command_parsers.add_parser("check")
    check_parser.add_argument("--matrix", default=MATRIX)
    add_image_parser = command_parsers.add_parser("add-image")
    add_image_parser.add_argument("--matrix", default=MATRIX)
    for option in ("rocm", "name", "base", "python"):
        add_image_parser.add_argument(f"--{option}", required=True)
    add_image_parser.add_argument("--gpus", required=True, help="the GPUs the image is built for (gfx950, or gfx942,gfx950)")
    verify_parser = command_parsers.add_parser("verify", help="(at the end of a build) whether the image holds what was verified")
    verify_parser.add_argument("--out", required=True)
    stack_parser = command_parsers.add_parser("stack", help="(in an image) whether it holds its image's stack; prints the verified entry")
    stack_parser.add_argument("--matrix", default=MATRIX)
    stack_parser.add_argument("--image", required=True, help="the image in compat/ (sglang-0.5.22-mi35x)")
    stack_parser.add_argument("--base", default="", help="what it was built on, when not its own SGLang image")
    stack_parser.add_argument("--evidence", default="")
    arguments = argument_parser.parse_args(argv)

    # Every command reports an expected failure as a RocmError, so it is turned into a message and an
    # exit status in one place.

    try:
        match arguments.command:
            case "resolve":

                # The selection depends on this environment: a base that no image names is
                # accepted only when SGLang is already installed in it.

                matrix = load_matrix(arguments.matrix)
                rocm = arguments.rocm or rocm_module.release_for(matrix, FRAMEWORK, base=arguments.base, image=arguments.image) or rocm_module.latest_release(matrix, FRAMEWORK)
                overrides = dict(setting.split("=", 1) for setting in arguments.set)
                base_has_framework = importlib.util.find_spec(FRAMEWORK) is not None
                selection = select(matrix, rocm, arguments.gfx, arguments.base or None, overrides, arguments.image or None, base_has_framework)
                print(write(selection, arguments.out), end="")
            case "check":

                # Problems go to stderr and set the exit status, so CI fails and shows all of them.

                problems = check(load_matrix(arguments.matrix))
                for problem in problems:
                    print(f"rocm_sglang.py check: {problem}", file=sys.stderr)
                if problems:
                    return 1
                print("rocm_sglang.py check: the Dockerfile, releases, cards and the verified list agree")
            case "add-image":

                # The digest is required up front, since check would reject the recorded image without
                # it.

                if "@sha256:" not in arguments.base:
                    raise RocmError(f"base {arguments.base} is not pinned by digest (@sha256:...)")
                gpu_names = [gpu_name for gpu_name in re.split(r"[,\s]+", arguments.gpus) if gpu_name]
                release_path = add_image(arguments.matrix, arguments.rocm, arguments.name, arguments.base, arguments.python, gpu_names)
                print(f"rocm_sglang.py add-image: {arguments.name} on release {arguments.rocm}, in {os.path.basename(release_path)} "
                      f"(no wheels, {', '.join(gpu_names)}; not verified until a run is recorded)")
            case "verify":
                print(rocm_module.verify(arguments.out))
            case "stack":

                # Only the entry itself goes to stdout, so it can be added to the verified list as it
                # is.

                rocm, differences = stack_check(load_matrix(arguments.matrix), arguments.image, arguments.base or None)
                if differences:
                    print(f"rocm_sglang.py stack: {arguments.image}: not its stack: " + "; ".join(differences), file=sys.stderr)
                    return 1
                print(f"rocm_sglang.py stack: {arguments.image} holds its stack (compat/rocm.yaml release {rocm})", file=sys.stderr)
                print(rocm_module.verified_entry(rocm, FRAMEWORK, arguments.image, arguments.evidence or "its stack, read from the image"), end="")
    except RocmError as error:
        print(f"rocm_sglang.py: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
