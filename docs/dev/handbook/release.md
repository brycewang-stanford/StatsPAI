# 发布流程与归档

> 从 CLAUDE.md §7 与「其它关键事项」 原样迁来（2026-10-30）。CLAUDE.md 只留硬约束和指向本文件的链接；发版之前先读完本文件。新的细则直接写在这里。

## 7. 发布

PyPI 凭据在 `~/.pypirc`——**不要**提交仓库、不要写进 memory。完整流程见 `memory/reference_pypi_publish.md`。

简流程：

1. Bump `pyproject.toml` + `__version__`。
2. 更新 [`CHANGELOG.md`](CHANGELOG.md)（`Added / Changed / Fixed / ⚠️ Correctness`）。
   版本号一改、tag 还没打，就进入**发版窗口**：`python scripts/release_gate.py --fix-census` 把 `docs/guides/stability.md` 与 `docs/jss_source_audit_dossier.md` 里的 registry 统计、`docs/index.md` 与 `docs/claims-and-evidence.md` 里按证据划分的估计函数个数改成当前值（后两页 2026-12-26 起纳入：1.64.0 发出去时它们还写着 1,210，计分卡已是 1,212）（同时把根目录 `server.json` 的两处版本号改成新版本），再 `python scripts/release_gate.py --check` 确认（pre-push hook `release-gate` 与 `tests/test_release_gate.py` 在窗口内强制统计一致，窗口外只查另外两项）。这三项是 1.33.0 / 1.34.0 漏掉、靠构建论文复制包才发现、各赔了一个补丁版本的问题：统计过时、正则被 ASCII 转写改了语义（模式里的非 ASCII 字符一律写 `\uXXXX`）、包内文本出现宣传措辞。
3. `pytest -q` 全绿 + `pytest tests/reference_parity/ -q` 必过。
4. `rm -rf dist/ && python -m build && twine check dist/*`。**再把 sdist 的文件清单对照 `git ls-files`**：`MANIFEST.in` 的 `recursive-include tests *` 会把工作树里被 gitignore 的本地产物一起打包——1.32.0 发版时先后抓到复现检查的临时目录、Track C 的 38 MB 共享输入、以及可由包内 `sp.datasets.nhefs()` 逐字节重生、因而不入库的 NHEFS 副本，sdist 一度从 25 MB 涨到 63 MB。新出现的 gitignore 产物目录要在 `MANIFEST.in` 里 `prune`。
5. 干净 venv 装 wheel 冒烟测试。
6. `git tag vX.Y.Z && git push && git push --tags`。**有 Claude Code 插件之后（1.57.0 起），tag 要打在第 9 步的锁文件提交上，所以先做第 7 步上传，再打 tag。**
7. `twine upload dist/*`。
8. 官方 MCP Registry 由 `.github/workflows/mcp-registry.yml` 自动更新（2026-12-17 起）：推送 `v<版本>` tag 后，它核对 tag 与 `server.json` 版本一致，等 PyPI 上出现该版本，再用 GitHub OIDC 登录（不要人，不要 secret）并发布，最后确认该版本 `isLatest: true`。registry 已有该版本时直接跳过（registry 不允许覆盖，重复发布报 400 `cannot publish duplicate version`）。发版后看一眼这个 workflow 是否绿；红了先看是哪一步，修好后在 Actions 里以该 tag 为 ref 手动 dispatch 重跑。手动路径只作备用：仓库根目录 `mcp-publisher validate`，`mcp-publisher login github`（本人在浏览器确认 device code，token 几分钟就过期，登录后立刻发），`mcp-publisher publish`。改成自动之前，1.44 到 1.46、1.51 到 1.53 都因为这一步漏掉或 401 没进 registry。核对命令：`curl -s "https://registry.modelcontextprotocol.io/v0/servers?search=statspai&version=latest"`。
9. **Claude Code 插件的 MCP 锁文件（2026-12-18 起）**：插件目录（Claude plugin directory）不接受 `uvx statspai==X`（PyPI 版本号不算锁定，发布后还能往版本里加文件），要求 `uv run --frozen` 加提交进去的 `uv.lock`，单文件小于 256 KiB。锁只能锁 PyPI 上已有的版本，所以 PyPI 上传之后、打 tag 之前跑 `python scripts/build_claude_plugin.py --lock`（需要联网和 `uv`），提交 `plugins/statspai/pyproject.toml` 与 `plugins/statspai/uv.lock`，推送，tag 打在这个提交上。statspai-plugin 仓库的每日同步会拒收锁的不是 tag 版本的插件目录（保留上一版）。升版本到 `--lock` 之间，`build_claude_plugin.py --check` 只提示锁落后，不报错。锁的 Python 范围是 `PLUGIN_PYTHON`（3.11 到 3.13，约 213 KiB）；`test_mcp_server_runs_from_the_lockfile` 和 `--check` 在超过 250,000 字节时报错，那时收窄范围。MCP 启动参数在文档给的 `uv run` 写法之外加了 `--link-mode hardlink`：`--isolated` 每次新建环境，macOS 第一次加载每个新放置的编译扩展都要检查，不加时每次启动约 64 秒，加了约 15 秒（2026-12-18 实测）。
10. tag 推送后：在 statspai-plugin 仓库手动触发同步（`gh workflow run sync.yml -R brycewang-stanford/statspai-plugin`，不必等每天 07:00 UTC 的定时任务），并在 statspai.com 仓库用 `scripts/export-statspai-functions.py <tag 所在的工作树>` 导出函数表。

**默认不发 GitHub Release（2026-09-26 起）。** 发版 = TestPyPI + PyPI（本地 twine）+ 打 tag，到此为止；**不要**跑 `gh release create`，也不要在网页上 Publish Release。原因：Publish Release 会同时触发两个不可逆动作——Zenodo 铸出永久不可删的 version DOI，以及 `ci-cd.yml` 的 `release: published` 再上传一次 PyPI（与本地 twine 重复）。只推 tag 两者都不触发。只有用户在**当前会话**明确要求（如期刊需要 Zenodo version DOI）时才发，并先按下文「Zenodo 归档」一条做核对；发版总结里要写明「未创建 GitHub Release」。

## Zenodo 与 JOSS 归档

- **Zenodo 归档：只有 "Publish 一个 GitHub Release" 会触发。** commit / push / 打 tag / 发 PyPI 新版都**不触发**归档。Publish Release 会同时触发 GitHub↔Zenodo 自动归档（铸出**永久不可删的 version DOI**）和 `ci-cd.yml` 的 `publish-prod`（上传 PyPI），一次两个不可逆动作——发之前务必先手动跑一轮 `ci-cd.yml` 的 `test_scope=full`，并核对 `.zenodo.json` / `CITATION.cff` 的标题、作者、ORCID、单位、license 与 `paper.md` 逐项一致。**顺序是先本地 twine 上传、打 tag，再建 Release**：两个上传步骤都带 `skip-existing: true`，文件已在 PyPI 上时跳过，不会报错也不会覆盖；先建 Release 则由 CI 抢先上传。
- **JOSS #10604 的归档已完成（2026-08-24）。** 时序上要注意：JOSS 要求**在 `recommend-accept` 之前**交出 archive DOI，不是接收之后——编辑 8/18 的 post-review checklist 明确索要 DOI 和版本号。本次交付的是 **v1.23.0**，version DOI `10.5281/zenodo.22085759`；concept DOI 仍是 `10.5281/zenodo.19933900`（永远指向最新归档）。此后再发 Release 会继续铸新的 version DOI，**不影响本次投稿**（JOSS 锚的是已提交的那一个）。
