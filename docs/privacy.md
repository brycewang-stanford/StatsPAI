---
description: What the StatsPAI Python package, its MCP server and its Claude Code plugin do with your data. They run on your computer, collect nothing and have no telemetry.
---

# Privacy

*Last updated: 2026-12-18.*

This page covers the open-source StatsPAI software: the `statspai` Python
package, the StatsPAI MCP server (`statspai-mcp`) and the StatsPAI plugin for
Claude Code. It does not cover hosted services or websites run by anyone
else; those have their own policies.

## Short version

StatsPAI runs on your computer. It does not collect, store or send personal
data or your research data. It has no telemetry, no analytics and no
accounts.

## The Python package

- Estimators, tables and figures are computed locally on the data you pass in.
- The package contacts the network only when you ask for a public dataset
  that is not bundled with it, for example `sp.datasets.mpdta()` or
  `sp.load_dataset("rdatasets:AER/CPS1985")`. It then downloads that file from
  where it is published (`zenodo.org`, `raw.githubusercontent.com`,
  `vincentarelbundock.github.io`, `friosavila.github.io` or `pped.org`) and
  keeps a copy in a local cache. The request asks for that file and carries
  no information about you or your data.
- Functions that read World Bank, FRED or SDMX data (`sp.datasets.from_worldbank`
  and the like) only reshape data you already fetched. They make no network
  calls.

## The MCP server

- It talks to your MCP client over stdio on your computer. With
  `--transport http` it listens on `127.0.0.1` unless you choose another
  address, which requires a token.
- It reads the data files you name. `STATSPAI_MCP_DATA_ROOTS` limits the
  folders it may read. It refuses network data URLs unless you set
  `STATSPAI_MCP_ALLOW_REMOTE=1`.
- Results go back to your MCP client. What the client then does with them,
  for example sending them to a language model, is up to the client and its
  own policy.

## The Claude Code plugin

- At the start of each session a hook writes one line,
  `export STATSPAI_GUARD=warn`, to Claude Code's environment file for that
  session, and checks which Python and StatsPAI version your project uses.
  It does not import or run your code.
- After each shell command Claude runs, a hook reads that command's output
  to find the lines the StatsPAI guard printed, and repeats the flagged ones
  to Claude. It keeps nothing and sends nothing anywhere.
- The plugin's MCP server is started with `uv`, which downloads the pinned
  packages from PyPI (`pypi.org`, `files.pythonhosted.org`) the first time.
  PyPI's own policy covers those downloads.

## Websites

This documentation site is served by GitHub Pages. It has no analytics and
sets no tracking cookies. Its pages load fonts from Google Fonts and the
MathJax script from jsDelivr, so those services see your IP address when you
open a page. GitHub's privacy statement covers the server logs that GitHub
keeps. The project site at statspai.com is a separate website with its own
privacy policy.

## Contact

Questions or concerns: open an issue at
<https://github.com/brycewang-stanford/StatsPAI/issues>.
