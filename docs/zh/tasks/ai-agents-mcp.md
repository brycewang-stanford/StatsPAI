---
description: 让 Claude Code、Codex、Cursor、Gemini CLI、WorkBuddy 或其他 MCP 客户端用 StatsPAI 做计量分析。内容包括安装、注册 MCP 服务器、添加 skill、验证，以及让结果可复现，附经过测试的命令和兼容性表。
---

# 用 AI 智能体做计量分析：Claude Code、Codex、Cursor、Gemini CLI、WorkBuddy 与 MCP

**简短回答。** 安装 StatsPAI，运行 `statspai mcp config --client claude-code`（或 `cursor`、`claude-desktop`、`vscode`、`windsurf`、`codex`），得到适用于你的客户端的注册命令。然后运行 `statspai mcp doctor`，确认客户端启动的是你刚装好的 StatsPAI。之后智能体就能发现估计量，在你的本地文件上拟合模型，并读取结构化结果（估计值、标准误、置信区间、诊断、未通过的假设检验、建议的下一步、引用），而不必去解析打印出来的表格。会写 Python 的智能体可以跳过 MCP，直接调用同样的函数，`AGENTS.md` 和 `llms.txt` 说明了怎么做。

## 1. 安装与注册

**让智能体来做。** 把下面这段请求粘贴到你要用的智能体里。它会自己执行本节的步骤，并告诉你装了什么。

```
--8<-- "docs/assets/agent-install-request.txt"
```

同样的请求也放在 [agent-install-request.txt](../../assets/agent-install-request.txt)，方便能抓取文件的智能体使用。**手动安装**的步骤如下。

```bash
pip install statspai
statspai mcp config --client claude-code
```

第二条命令会打印适用于当前解释器的注册命令，例如

```bash
claude mcp add --scope user statspai -- /path/to/python3 -m statspai.agent.mcp_server
```

它特意用绝对路径指定解释器。如果客户端启动的是裸的 `statspai-mcp` 命令，运行的会是 `PATH` 上排在最前面的环境，那可能是别的项目里的旧版 StatsPAI。然后检查一下。

```bash
statspai mcp doctor
```

`doctor` 列出所有已配置的客户端和每个客户端实际导入的 StatsPAI 版本，并运行一次自检（列出工具，再跑一个回归）。对于用 JSON 配置的客户端，`statspai mcp config --client cursor --write` 会直接修改配置文件，并保留一份带时间戳的备份。

### Gemini CLI、WorkBuddy 和其他客户端

- **Gemini CLI**。`statspai mcp config --client gemini` 打印一行 `gemini mcp add --scope user statspai ...`。加上 `--write` 会把这一项合并进 `~/.gemini/settings.json`，其他设置保持不变。
- **WorkBuddy**（腾讯）。`statspai mcp config --client workbuddy --write` 写入 `~/.workbuddy/mcp.json`。然后打开 WorkBuddy 的 MCP 设置，对 `statspai` 点 **Trust**。未被信任的服务器，其工具无法调用。不要编辑 `~/.workbuddy/.mcp.json`（文件名以点开头），WorkBuddy 会重新生成它。
- **Trae、Cherry Studio、Cline 等使用 `mcpServers` JSON 配置块的客户端**。把 `statspai mcp config --client cursor` 打印的配置块粘贴到客户端的 MCP 设置里（“手动添加”）。这些客户端没有在这里测试过。
- **网页聊天（ChatGPT、claude.ai、网页版豆包）**。它们只接受远程服务器，无法在你的电脑上启动程序。请使用上面的桌面或命令行客户端，或者让聊天界面写出 StatsPAI 代码，再自己运行。

### Skill（可选，适用于会读取 `SKILL.md` 的客户端）

StatsPAI 自带一个分析 skill，告诉智能体工作顺序（设计 → 估计 → 审查 → 敏感性分析 → 报告）以及该报告哪些数字。把它装到你的客户端查找 skill 的位置。

```bash
statspai skill install                                # Claude Code: ~/.claude/skills
statspai skill install --target ~/.workbuddy/skills   # WorkBuddy
statspai skill install --target ~/.gemini/skills      # Gemini CLI
```

### Claude Code 插件（检查每一次估计器调用）

在 Claude Code 里，插件会装好 skill 和 MCP 服务，并对智能体运行的每条命令打开 `sp.guard`。之后每次调用主要的估计器，拟合之前先用 `sp.preflight` 对照数据检查，拟合之后再用 `sp.audit` 读结果。检查没过，智能体在写答案之前就会收到提醒。估计值不会被改动。

```console
/plugin marketplace add brycewang-stanford/statspai-plugin
/plugin install statspai@statspai
```

项目环境需要 StatsPAI 1.57.0 或更高版本。详见 [Claude Code 插件与 `sp.guard`](../../guides/claude_code_plugin.md)（英文）。

## 2. 在客户端里验证

向智能体提一个具体的问题，例如 *“用 StatsPAI 的工具，在 /data/card.csv 上做 lwage 对 educ 的 2SLS，用 nearc4 作为 educ 的工具变量，控制 exper、expersq、black、south、smsa，并报告第一阶段 F。”* 智能体应当调用 `ivreg` 工具，并报告 Card (1995) 数据上的估计值 0.132（标准误 0.049）。在客户端的 `env` 配置块里用 `STATSPAI_MCP_DATA_ROOTS` 限制服务器能读取的文件夹。远程 URL 默认关闭，除非设置 `STATSPAI_MCP_ALLOW_REMOTE=1`。

## 3. 给智能体一份研究方案

如果允许智能体反复换设定，直到结果“成立”为止，它总能找到一个。先把研究写下来，再让智能体按这个文件运行。

```bash
statspai protocol init study --design iv --y lwage --treat educ \
    --instruments nearc4 --covariates exper expersq black south smsa \
    --data card.csv --checkpoint
statspai protocol run study --data card.csv
statspai protocol verify study
```

运行到检查点（checkpoint）时会停下，等人来回答。每个估计值都会被记录，并报告哪些估计不在文件的声明之内。MCP 服务器不会代为回答检查点。文件格式，以及这项检查不能说明什么，见 [Study protocols](../../guides/study_protocol.md)（英文）。研究方案需要 StatsPAI 1.56.0 或更高版本。

## 4. 在 Python 里做同样的事

会写代码、跑代码的智能体直接使用函数注册表。

```python
import statspai as sp

hits = sp.search_functions("staggered adoption event study")
print(sorted(h["name"] for h in hits[:3]))
card = sp.describe_function("callaway_santanna")   # assumptions, failure modes, alternatives
print(card["alternatives"][:3])

r = sp.ivreg("lwage ~ (educ ~ nearc4) + exper + expersq + black + south + smsa",
             data=sp.datasets.card_1995())
print({k: v for k, v in r.to_dict(detail="minimal").items() if k == "n_obs"})
```
```text
['callaway_santanna', 'event_study', 'sun_abraham']
['sun_abraham', 'did_imputation', 'sdid']
{'n_obs': 3010}
```

`r.violations()` 列出未通过的假设检验，`r.next_steps()` 建议后续步骤，`r.cite()` 返回经过核验的 BibTeX。[Agent API guide](../../guides/agent_api.md) 和 [MCP workflow for economists](../../guides/economist_mcp_workflow.md)（均为英文）涵盖完整流程（识别设计 → 估计 → 审查 → 敏感性分析 → 导出）。

## 兼容性

| 客户端 | 2026-11-12 的状态 | 用法 |
| --- | --- | --- |
| Claude Code（VS Code 扩展） | **已测试**，列出了工具，并在本地 CSV 上调用了 `ivreg` | `statspai mcp config --client claude-code` |
| 任何 stdio MCP 客户端（协议 2025-06-18 握手） | **已测试**，在全新环境中使用 PyPI 上的 StatsPAI 1.43.0，跑通 `initialize`、`tools/list`（默认配置下 45 个工具）和 `tools/call ivreg` → 0.13229（标准误 0.04923） | `statspai-mcp` 或 `python -m statspai.agent.mcp_server` |
| Claude Desktop、Cursor、Windsurf、VS Code、Codex | 配置由 `statspai mcp config` 生成，当天没有重新做端到端测试 | `statspai mcp config --client <name> [--write]` |
| Gemini CLI | 注册命令已于 2026-12-16 与 gemini-cli 自带的 `gemini mcp add` 核对（它不接受命令前的 `--`，所以打印的命令里没有） | `statspai mcp config --client gemini [--write]` |
| WorkBuddy | 文件位置于 2026-12-16 从 WorkBuddy 应用中读取，未做端到端测试 | `statspai mcp config --client workbuddy --write`，然后点 Trust |

服务器支持 MCP 协议修订版 2024-11-05 到 2026-07-28（`statspai-mcp --version` 会把它们打印出来）。

## 让智能体做分析的基本规则

- **数据留在本地**。MCP 服务器读取的是你机器上的文件。智能体发给模型提供方的是工具输出，可以用 `detail="minimal"` 让它保持很小。不要让它处理你不能与该提供方共享的数据。
- **模拟的示例数据有标注**。一些自带数据集是借用真实研究名称的模拟复制品。每个数据框都带有 `attrs["simulated"]`，在它们上面得到的结果不代表真实研究。
- **查看证据等级**。`sp.parity_status(name)` 告诉智能体某个函数的数字是否与 Stata 或 R 比较过。智能体用到没比较过的函数时，应当说明这一点。
- **要求给出代码**。好的智能体回答会包括它运行的调用、StatsPAI 版本和数据哈希（每个 MCP 结果中的 `data_provenance`），方便别人重跑。

**系统学习。** 免费在线教材《用 AI 智能体做因果推断》[第 33 章](https://brycewang-stanford.github.io/statspai-book/zh/33-directing-agents.html)和[第 34 章](https://brycewang-stanford.github.io/statspai-book/zh/34-crews-evaluation.html)，配有 Python、Stata 和 R 代码。

---

*测试于 2026-11-12（MCP 检查用 PyPI 上的 StatsPAI 1.43.0，Python 代码块用 1.43.1，由 `tests/test_docs_task_pages.py` 运行）。
[报告问题](https://github.com/brycewang-stanford/StatsPAI/issues)。*

本页英文版见 [Econometrics with AI agents](../../tasks/ai-agents-mcp.md)。
