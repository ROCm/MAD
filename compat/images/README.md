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

No MAD image is a named spec today. MAD's distributed-inference images are **stacks**, one file
each in [`compat/stacks/`](../stacks/README.md), built with the generic
`docker/mad_stack.ubuntu.amd.Dockerfile` and no madengine ([docs/stacks.md](../../docs/stacks.md)).

A build can generalize an image into this form: `madengine build --emit-config DIR` places the
image under the stack it is closest to (`extends` and only what differs) -- see
[docs/context_as_code_developer_guide.md](../../docs/context_as_code_developer_guide.md#from-a-build-to-the-matrix).
