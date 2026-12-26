# PaperBot 七组研究培养基础部署包

本包用于因子、模型、风控与组合优化、期权、CTA、高频交易和AI Agent七组的八周培养。各组完整Prompt均包含检索、全文核验、筛选、教学HTML、质检、发布数量和能力验收。可以作为现有PaperBot的配置与教学流水线参考，也可以在Python 3.11及以上环境运行本地流程。

## 已实现的本地功能

- 七组56周课程、AI Agent方向配置、辅助材料、实践工单与验收。
- 按周和批次生成任务；arXiv元数据检索；向外部研究Agent输出完整请求。
- 逐维评分、完整章节、材料数量、证据记录及重复发布检查。
- 从结构化教学内容生成离线独立HTML、批次索引和待投递消息JSON。
- 同版本幂等、旧文复习标记、演示隔离和排期日历生成。

本程序不自带语言模型，不自动获取全文，也不向企业微信群发送消息。正式教学内容由已接入检索和全文能力的研究Agent提供；参考程序验证结构和规则，无法单独证明论文结论正确。未设置开训日、Agent适配器和发布端时，仅运行本地已配置功能。

## 环境与快速运行

在解压后的 paperbot 目录执行，需要 Python 3.11 及以上环境和 Asia/Shanghai 时区数据；核心运行器只用 Python 标准库。

~~~bash
python3 paperbot.py plan --group factor --week 1 --batch A
~~~

## 正式材料工作流

~~~bash
python3 paperbot.py discover --query 'all:"factor investing" AND all:stock' --max-results 30 --output work/discover.json
python3 paperbot.py gather --group options --week 3 --batch A --output work/options-week3-A.input.json
python3 paperbot.py prepare --group factor --week 1 --batch A --candidates work/candidates.json --output work/request.json
python3 paperbot.py validate work/publication.json
python3 paperbot.py build work/publication.json --output-dir output
~~~

discover只发现元数据，metadata_only不能直接标成全文核验。实际选文需按组Prompt补充正式出版、作者主页等来源，获取正文后再评分。arXiv多次请求应串行并至少间隔3秒。查询是arXiv语法；课程内通用查询式应由检索Agent按数据源转换。PaperBot优先使用requests并发送Atom Accept和描述性User-Agent；仅在requests不可导入时回退urllib。

`gather`读取指定组别该周的`weekly_plan.search_queries`，串行抓取并按arXiv ID去重，写出可直接作为`candidates --input`的metadata-only候选输入。所有条目都会保持`screened_unverified`，不写入分数或角色建议；需下载和阅读全文后才能升级。

prepare生成的request.json包含完整Prompt、当周课程、选文槽位、候选及输出schema。将其交给现有PaperBot或工具型Agent，返回publication.json；不能拿演示文件当成真实内容。缺少原文或材料时保留不完整结果，validate会阻断正式发布。

## 人工选文闸门（离线）

候选文件先由人工或上游离线输入生成；本地命令不检索、不调用模型。候选分为`fulltext_verified`（可选）和`screened_unverified`（仅供参考，不可选）两层：

~~~bash
python3 paperbot.py candidates \
  --input work/candidate_input.json \
  --session-key options-week1-A \
  --output work/options-week1-A.json \
  --html work/options-week1-A.html
~~~

同一session且输入未变化时重复运行保持原文件和编号不变。输入变化必须显式使用`--force`；旧文件会保留为`*.revNNN.json`。

负责人通过离线HTML候选表查看编号、标题、作者、年份、来源、五维分数、逐维理由、建议角色和核验状态，然后写入selection文件：

~~~bash
python3 paperbot.py select \
  --candidate-file work/options-week1-A.json \
  --week 1 --batch A \
  --core 2 --supplement 3 \
  --presenter "2=A,3=B" \
  --output work/options-week1-A.selection.json
~~~

selection会绑定candidate文件SHA-256，并拒绝未知编号、重复编号、错误周次配额、未全文核验候选、非法角色、空主讲人和hash不匹配。准备Agent请求时可额外传`--selection-file`，请求只包含已选候选：

~~~bash
python3 paperbot.py prepare --group options --week 1 --batch A \
  --candidates work/options-week1-A.json \
  --selection-file work/options-week1-A.selection.json \
  --output work/request.json
~~~

本地`author`命令只生成已选材料的离线预览和authoring manifest，用于验证闸门及幂等行为；它不生成真实教学内容：

~~~bash
python3 paperbot.py author \
  --candidate-file work/options-week1-A.json \
  --selection-file work/options-week1-A.selection.json \
  --week 1 --batch A --output-dir work/authoring
~~~

相同candidate和selection hash会返回`authoring_idempotent`且不重新生成。selection改变会创建新的`revNNN`目录，保留旧HTML和manifest。

## 接入现有模型或Agent

适配器从stdin读取一个request JSON，执行真实检索、原文核验、选材与教学写作，stdout只返回一个publication JSON，日志写stderr。它必须能够取得原始内容，不能仅靠模型已有知识填写全文核验。

设置PAPERBOT_AGENT_COMMAND为实际已安装适配器的命令参数JSON数组。例如：

~~~bash
export PAPERBOT_AGENT_COMMAND='["python3","/实际路径/paperbot_adapter.py"]'
python3 paperbot.py run-agent work/request.json --output-dir output --timeout 300
~~~

上面的路径必须替换成你们现有运行入口；本包没有虚构某家模型的接口。没有该变量时，run-agent返回awaiting_agent。代码采用shell=False，不把论文文字作为命令执行。密钥使用部署环境现有secret机制，不写入Prompt或发布目录。长篇全文阅读和多页生成可能超过300秒，应按实际服务能力配置超时；失败时保留已有任务和证据。

## 每周数量及排期

第1至2周每组两批，A/B每批1核心论文加1辅助材料，共4项/周。第3至8周每组一批，每批2核心论文加1辅助材料，共3项/周。每组八周26次材料发布、10个批次。前两周核心位分别使用weekly_plan.core_slots的第1和第2项；后六周同批使用两项。

辅助材料可以是互补论文、作者讲义、课程章节、技术教程、官方文档或内部规范，必须标真实类型。第8周可复习旧文，用revisit和revisit_reason说明新目标。发布次数与新增独立文献数分开。

config/runtime.json的program_start_date保留null，需填你们实际开训周一（YYYY-MM-DD），再运行：

~~~bash
python3 paperbot.py schedule --output work/schedule.json
~~~

schedule只生成建议日历，不安装定时器。默认Asia/Shanghai前两周周二、周五18:00，后六周周五18:00。若需改时间，应同步修改排期代码或接入现有调度器，让Prompt描述保持一致。部署方在实际服务器调度器中注册任务；每次按schedule中的group、week、batch准备任务，交Agent，校验后build。

## 发布渠道接入

build只生成ready_local。输出目录的outbox.json是待投递内容，不是发送回执。把index.html及同目录内容整体托管到已授权的文件或页面服务，再由现有企业微信Bot或发布接口发送索引链接。使用实际群映射；每组每批最多一条汇总通知。发送成功回执记录delivered，失败只重试投递。参考运行器未实现该发布适配器，不能根据outbox存在声称群里已收到。

## 重要数据契约

- group_id取factor/model/risk_portfolio/options/cta/hft/agent。
- week为1至8；W1至2的batch允许A/B，W3至8只允许A。
- 核心material_type必须paper；辅助可为paper、author_notes、textbook_section、internal_tutorial、official_docs或internal_spec。
- paper_id使用真实稳定文献标识；同一研究不同版本应先规范化。
- verification记录上游已读全文的来源证据，只看摘要不能填fulltext_verified。
- score为五个已加权实际分数：relevance30、pedagogy25、method_evidence20、readability_transparency15、complementarity10；五项合计100，不是0至5原始档位。
- 五个维度只使用源Prompt package第04节第5步的定性标准：方向“研究任务、对象、频率和关键问题是否直接相关”；教学“先修要求适中、解释链清晰、容易用小例子讲明白”；方法证据“理论假设明确，实验对照合理，关键结论在原文有依据”；可读性“能定位关键公式、数据、步骤和评价口径；不把无法解释的黑箱排成基础核心”；互补“是否构成‘基础→方法→限制’的递进而非重复”。来源为七组独立完整Prompt各对应文件:64-68；源文件没有维度内部数值分段。
- total_score必须等于五个维度之和；core 80、supplement 70是角色推荐参考，validator只警告不阻断；不再有18/12/12单维最低分。
- score_evidence给原文证据或课程、资源及材料组合的判断依据。
- lesson含12节固定id、objectives和glossary。body用段落数组；代码及公式使用独立字段。
- formula可用白名单MathML并保留expression可读文本；复杂TeX应由现有公式转换器先处理，不直接显示未渲染控制符。
- execution_status=verified只用于真正执行且保留输出的代码，本地build不执行示例。
- 同release_id同内容重跑返回idempotent；变更内容使用新版本ID并保留历史。
- 学术准确性由上游审阅负责，脚本检查结构、规则并生成HTML。

## 目录

prompts/：七份独立完整Prompt和可选的分阶段Prompt。
config/：七组方向、56周课程与运行策略。
schemas/：结构化教学输出契约。
docs/：详细手册和流水线规范。

## 真实上线需要填入的项目资料

1. 现有PaperBot仓库或运行入口，以及Agent调用方式。
2. 实际开训周一、各组会议与发布时间。
3. 七组可用数据、算力、项目接口及成员前置能力。
4. 内容托管位置、七组发布目标及现有凭证配置方式。

本包是供现有 PaperBot 接入的基础程序与配置，模型、调度和发布接口需要部署方接入。

## 参考

- arXiv API User Manual：https://info.arxiv.org/help/api/user-manual.html
- Python zoneinfo：https://docs.python.org/3/library/zoneinfo.html


## 交付说明

本交付包已移出测试、历史校验报告及演示数据和输出。schemas/publication.schema.json 是模型输出接口所需的数据格式定义，予以保留。程序中的正常内容检查和 Prompt 中的论文核验要求保持原样。
