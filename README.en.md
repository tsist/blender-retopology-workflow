# Blender Retopology Workflow

[中文](README.md) · [v1.0.0 downloads](https://github.com/tsist/blender-retopology-workflow/releases/tag/v1.0.0) · [Illustrated repair guide](skills/blender-retopology/references/atlas.md)

An offline Blender workbench for rebuilding rings, protecting boundaries, repairing selected triangle pairs and fitting character meshes. The sidebar and command-line tools share the geometry code. The UI, agent skill, detailed examples and many diagnostics are in Simplified Chinese.

<img src="docs/workbench.png" width="720" alt="Blender retopology panels and the 48-segment sleeve exercise">

## Local patches in 1.3.0 (unreleased)

Run the current source to use the [patch workflow](skills/blender-retopology/references/patch.md). Agents can inspect mesh names, preview alternative row counts or pole placements on closed wall bands and planar transitions, then apply one verified choice to a fresh file. The edit-mode face menu also supports patch preview. Downloads below are for 1.0.0.

Use `rim_fit` for editable circular shoulders that must retain the previous level-2 surface. A live subdivision modifier drives a detail mesh via triangle coordinates. Apply verifies matching tessellation and a bidirectional distance bound. Move existing points freely and recheck edited dimensions. Return to the previous cage before changing connectivity. `rim` rebuilds just the cage and `faceted` handles twisted bands. All three cap control mesh drift at 0.01 mm. See [verification and examples](skills/blender-retopology/references/contours.md).

## Choose a download

For the current [agent skill](skills/blender-retopology/SKILL.md) and the [experimental V7/V7R workflows](#experimental-mechanical-meshes-and-game-lods), use a complete checkout of this source tree. The downloads below are for v1.0.0.

- **Blender extension** — Open Preferences → Add-ons → Install from Disk and select [retopology_workflow-1.0.0.zip](https://github.com/tsist/blender-retopology-workflow/releases/download/v1.0.0/retopology_workflow-1.0.0.zip) directly. Press **N** in the 3D Viewport and open **重拓扑**. Use **重拓扑工作台** for static mesh editing and **角色贴合** for fitting. Work on a copy of a trusted file.
- **Windows x64 bundle** — Extract the [full toolkit](https://github.com/tsist/blender-retopology-workflow/releases/download/v1.0.0/blender-retopology-workflow-1.0.0-windows-x64.zip) into a writable directory. It includes sources, the skill, examples and native libraries. Use the separate extension ZIP for persistent installation.
- **Agent skill** — Extract the [skill ZIP](https://github.com/tsist/blender-retopology-workflow/releases/download/v1.0.0/blender-retopology-skill-1.0.0.zip) to your agent's skills directory, preserving `blender-retopology/SKILL.md`. Set `RETOPO_ROOT` to the extracted toolkit root and `BLENDER_EXE` to the Blender executable in the agent environment. Optionally set `RETOPO_SKILL` to the directory containing the separately installed skill.

[SHA-256 checksums](https://github.com/tsist/blender-retopology-workflow/releases/download/v1.0.0/SHA256SUMS.txt) cover all three release archives.

## Try the sleeve exercise

Tested on Windows x64 with Blender 5.3.0. The CLI requires build `02f0899d78e3` with its bundled Python 3.13 and NumPy 2.3.4. Run PowerShell 7 from the repository or extracted toolkit root. Adjust the executable path as needed.

```powershell
$env:BLENDER_EXE = Join-Path $env:ProgramFiles 'Blender Foundation/Blender 5.3/blender.exe'
$env:RETOPO_ROOT = $PWD.Path
$demo = & ./blenderctl.ps1 examples | ConvertFrom-Json
if ($LASTEXITCODE -or !$demo.ok) { throw 'Fixture generation failed' }
$src = $demo.data.Sleeve.path
$info = & ./blenderctl.ps1 retopo inspect $src | ConvertFrom-Json
if ($LASTEXITCODE -or !$info.ok) { throw 'Inspection failed' }
$out = Join-Path $PWD ('work/trial-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
& ./blenderctl.ps1 retopo run $src --expected-sha256 $info.data.input_sha256 --request ./skills/blender-retopology/assets/examples/ring.json --output "$out/sleeve48.blend"
```

The new file should contain an eight-ring, 384-quad candidate. The outer control diameter increases by 2 mm to 42 mm. To open the temporary sidebar session, run `& ./blenderctl.ps1 retopo open "$out/sleeve48.blend"`. A session copy is created before editing. Save your changes in that window before closing it.

## Operating limits

Use `discover --summary` to see four command groups and `discover --action retopo.ring` to inspect an operation. Use `retopo describe` or `retopo-person describe` for fields. The interface versions reported by individual components are independent of the release version.

| Group | Scope |
|---|---|
| `retopo` | Inspect, start a copy, show, mark, select, generate, rebuild rings, repair, preview and apply patches, adopt manual edits or step back |
| `retopo-person` | Inspect, fit while retaining vertex order, refit a draft or loft a section |
| `retopo-queue` | Initialize, run, check or cancel a local queue. Resume with the same job directory and name. Exit 3 on run means unfinished items. |
| `retopo-appearance` | Read-only material and render UV checks. Inspect both results separately. |

Use local files on the same drive. Character requests and inputs require absolute paths inside the toolkit. Queue sources also stay inside the toolkit. Use fresh output names in existing directories under `work` or `runtime/audit`. Keep logs and project data private. Recreate queues after changing inputs, source code or native libraries.

Static candidates generally leave the original renderable. Dense operations produce geometry-only files with rendering disabled. Character outputs may render alongside unrelated drafts. Check visibility, surface quality, material assignment, UVs and deformation before production use.

## Experimental mechanical meshes and game LODs

The **full source tree** includes separate [V7](tools/blenderctl/retopo_v7.ps1) and [V7R](tools/blenderctl/retopo_v7r.ps1) entry points. The sidebar extension and v1.0.0 downloads omit them. Set §BLENDER_EXE§ to the supported build and run either script with §-CheckHost§ from PowerShell 7. The [Chinese guide](skills/blender-retopology/references/game-lod.md) describes the input contract, editing workflow, inspection criteria, Tripo comparison and fallback options. See the [procedural box smoke test](tests/game_lod_smoke.py) for an executable example.

V7 generated all 28 regression models. None passed every production check, including the cost of all three levels, editable geometry and fit. The three new holdouts also failed full acceptance. V7R targets uniform radial edits. On one benchmark, motion passed in 96 of 96 exports, while dense wall checks passed in only 75. Four additional controls were checked. V7R has no independent holdout result.

Work on copies of closed binary STL or supported triangle PLY inputs. Check functional dimensions against the changed design after each edit. A successful reopen only confirms that processing completed. Keep the exact source distribution that created the project. The two versions reject each other's files.

## Build

For the extension alone, run `python scripts/build_extension.py` with Python 3.13. For a queue containing `auto`, use the full release or build both libraries once in a clean checkout with `./scripts/build_native.ps1` using Visual Studio x64 C++ tools and the Windows SDK. All other routes work from source. See the [build and test commands](README.md#从源码构建和验证). Run `python scripts/package_release.py` from a clean Git checkout with both libraries built to create the three archives and their checksums.

[GPL-3.0-or-later](LICENSE) · [Credits](NOTICE.md) · [Changelog](CHANGELOG.md)
