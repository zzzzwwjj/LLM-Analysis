# Skill 通用化变更记录

上游版本：`/workspace/llm-analysis-site`（面向某个特定 harness / 目录约定书写）。
本仓库内的 `skill/llm-analysis-site/` 是同名 skill 的**本地化 + 通用化**版本，
目标：**放进任何 harness、任何工作目录、任何 OS 都能直接跑**。

---

## 1. 去掉的硬编码

| # | 上游写法 | 问题 | 现在 |
|---|---|---|---|
| 1 | `node "$HOME/.gemini/config/skills/llm-analysis-site/scripts/xxx.cjs"`（SKILL.md 中 6 处） | 换 harness / 换用户即失效 | `node "$SKILL_DIR/scripts/xxx.cjs"`，`$SKILL_DIR` 由调用方或 skill 安装位置给出 |
| 2 | 构建脚本"自动取第一个非 index 的 html" | 多 deck 仓库必翻车 | `--entry <file.html>`，保留无参回退 |
| 3 | 数据规范固定 `data/model-spec.json` + 固定 `id="model-spec-data"` | 改名就断链 | `--spec <rel>`，script id 由 basename 派生 |
| 4 | CSS / engine 固定 `src/custom.css` / `src/engine.js` | 无法复用现成结构 | `--css` / `--engine` |
| 5 | 1 MiB 上限写死在两个脚本里 | 无法按环境收紧/放宽 | `--max-bytes`（构建、布局审计、发布器三处统一） |
| 6 | 发布必须 `gh` CLI 已登录 | 裸机 / CI 里 `gh` 常常没有 | `--token-file` / `GITHUB_TOKEN` / `GH_TOKEN` / `gh auth token` 四级回退，纯 REST 实现 |
| 7 | 仓库名必须 `owner/repo` 且靠 `gh` 推断归属 | 无法纯 token 工作 | `--repo name` 时用 token 对应的 `/user` 补全 owner |
| 8 | 脚手架不可重入（直接覆盖） | 二次执行抹掉产物 | 幂等，`--force` 才覆盖 |
| 9 | 示例命令只有 PowerShell | Linux/macOS 用户无法照抄 | 每处给 bash + PowerShell 两种写法 |
| 10 | 布局审计只扫**静态** HTML 里的 `<text>` | 运行时生成的 SVG（本站的算子框图）完全逃过检查 | 静态扫描保留，另在 `tests/` 里加"框图矩形互不重叠且在 viewBox 内"不变量（清单第 13 点） |

## 2. 新增的能力

- **`build_and_verify.cjs`**：`--check`（CI 模式：产物与源码不一致就失败）、`--no-tests`、
  `--no-layout`、缺失的本地 `src=` 资产直接报错而不是静默跳过。
- **`verify_svg_layout.cjs`**：`--max-bytes`、`--quiet`、`data-nocheck` 白名单、
  `.deck-bar` 三列栅格检查（防止切换页签时 tab 条漂移）、跳过 `raw/` 等非分发目录。
- **`publish_github_pages.cjs`**：完全重写。GitHub REST Git Data API（blob → tree → commit → ref），
  自动建仓、自动初始化空仓、自动开 Pages、写 `.published.json`，并在发布前**拒绝超大文件**。
- **`scaffold_site.cjs`**：`--entry` / `--lang` / `--force`，生成可直接跑通的最小 deck +
  一份能过 `node:vm` 的 `tests/audit.test.cjs` 模板。
- **`SKILL.md`**：新增第 0 节"Where things live"（路径表 + 可移植规则表）、第 3 节"适配到别的模型/栈"、
  第 4 节"不可谈判项"；所有脚本调用改为 `$SKILL_DIR`，并声明工具无关（CUDA / Ascend / ROCm / 纯解析）。
- **`references/`**：同步去掉 `$HOME/.gemini/...` 路径；审计清单从 12 点扩到 13 点。

## 3. 保持不变的（有意为之）

- 三条核心工程原则：零运行时依赖 + `file://` 安全、认知诚实与来源标注、模块化源码 + `node:vm` 审计。
- 7 页签 / 7 阶段的工作流骨架。
- 11 条"一次做对"护栏（`references/author-prompt-distillation.md`），因为它们是领域知识而非环境假设。

## 4. 兼容性说明

- 脚本只依赖 Node 内置模块（`fs` / `path` / `vm` / `crypto` / `child_process`）与 Node 18+ 的全局 `fetch`。
- 没有 `package.json`、没有 `node_modules`、没有构建工具链。
- 构建产物的 `<script>` 顺序约定：`*-data`（内联 JSON）→ `*-data-loader`（同步 JS 包装）→ `engine-script`；
  新增数据源只需往 `data/` 丢一个 `*.bundle.json`。
