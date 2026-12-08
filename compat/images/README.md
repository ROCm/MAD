# Named image specs

Each `<name>.yaml` here is an image spec (the format of `scripts/<dir>/image_spec.yaml`)
that several workloads share. A card selects one through madengine's OmegaConf
interpolation and may override any part of it:

```json
"image_spec": "${images.<name>}"
"image_spec": {"extends": "${images.<name>}", "gpu_arch": "gfx950"}
```

A spec may give its base per GPU architecture (`base: {gfx942: ..., gfx950: ...}`), select
other builds on one GPU (`variants.<arch>`), extend another spec (`extends: ${images.<name>}`),
put files from `docker/` into the image (`copy`), and run checks after its components
(`finish`). Its components are builds authorized in `compat/rocm.yaml`.

No MAD image is a named spec today. MAD's distributed-inference images are **framework images**:
one Dockerfile per framework (`docker/vllm.ubuntu.amd.Dockerfile`,
`docker/sglang.ubuntu.amd.Dockerfile`), the builds of a release's named image from `compat/rocm.yaml`
`releases` (the one a model's recipe names, e.g. `image: wide-ep`), or a recipe's own `image:` block,
built with plain `docker build` or madengine
([docs/images.md](../../docs/images.md)).

`madengine build --emit-config DIR` can generalize a hand-built image into this spec form; MAD does
not use that output until madengine writes framework-image build arguments -- see
[docs/context_as_code_developer_guide.md](../../docs/context_as_code_developer_guide.md#from-a-build-to-the-matrix).
