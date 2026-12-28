---
layout: post
title: "Google Research: Gemini Enterprise Agent PlatformのAgentic RAGで信頼性の高い応答を実現"
description: "Google Researchが提案するマルチエージェント型Agentic RAGの設計。Sufficient Context Agentによる反復検索ループ制御とFramesQA評価を解説"
categories: [blog, tech_blog]
tags: [agentic-rag, google, gemini, multi-agent, sufficient-context, rag, llm]
date: 2026-12-29 12:00:00 +0900
source_type: tech_blog
source_domain: research.google
source_url: https://research.google/blog/unlocking-dependable-responses-with-gemini-enterprise-agent-platforms-agentic-rag/
zenn_article: 2e2c9d5a5abf78
zenn_url: https://zenn.dev/0h_n0/articles/2e2c9d5a5abf78
math: true
mermaid: true
target_audience: "修士学生レベル"
---

## ブログ概要（Summary）

本記事は [Unlocking dependable responses with Gemini Enterprise Agent Platform's Agentic RAG](https://research.google/blog/unlocking-dependable-responses-with-gemini-enterprise-agent-platforms-agentic-rag/)（Google Research, 2026年6月5日公開）の解説記事です。

Google ResearchとGoogle Cloudの共同プロジェクトとして発表されたこのブログでは、単一ステップのRAG（Retrieval-Augmented Generation）が抱えるマルチホップ質問への対応限界を指摘し、**マルチエージェント型Agentic RAG**のアーキテクチャを提案している。中核となるのは**Sufficient Context Agent**で、検索結果の十分性を判定し、不足があれば反復的に再検索を行うループ制御を実現する。FramesQAベンチマークにおけるcross-corpus精度90.1%の達成が報告されている。

この記事は [Zenn記事: LangGraph×Qdrant契約書検索の自律型RAG](https://zenn.dev/0h_n0/articles/2e2c9d5a5abf78) の深掘りです。

## 情報源

- **種別**: 企業テックブログ
- **URL**: [https://research.google/blog/unlocking-dependable-responses-with-gemini-enterprise-agent-platforms-agentic-rag/](https://research.google/blog/unlocking-dependable-responses-with-gemini-enterprise-agent-platforms-agentic-rag/)
- **組織**: Google Research + Google Cloud
- **著者**: Cyrus Rashtchian（Research Scientist）、Da-Cheng Juan（Engineering Manager）
- **発表日**: 2026年6月5日
- **製品**: Gemini Enterprise Agent Platform（Cross-Corpus Retrieval powered by Agentic RAG, Public Preview）

## 技術的背景（Technical Background）

### 単一ステップRAGの限界

従来のRAG（Vanilla RAG）は「検索→生成」の一方向パイプラインで構成される。クエリに対してリトリーバが関連ドキュメントを1回検索し、その結果をLLMに渡して回答を生成する。このアプローチには以下の構造的限界がある。

**マルチホップ質問への対応不能**: Googleのチームは、「Project Xで使用されているサーバーのスペックは？」というクエリを例に挙げている。単一ステップRAGではProject Xに関するドキュメントからサーバーIDは取得できるが、そのIDを使って別のデータベースからスペック情報を検索する2回目の検索は実行されない。結果として部分的な回答または「情報が見つかりません」という応答になる。

**情報の「島」問題**: エンタープライズ環境では、情報が複数のデータソースに分散して格納されている。財務データ、プロジェクト管理ログ、技術仕様書といった異なるシステムに跨る質問に対し、単一のリトリーバでは対応できない。Googleのチームはこれを「islands of data」と表現している。

### なぜAgentic RAGが必要か

上記の課題に対し、ブログでは**計画（Plan）・推論（Reason）・反復的データソースアクセス（Interact iteratively）**を行うエージェントをRAGパイプラインに組み込む「Agentic RAG」を提案している。これはZenn記事で解説した自律型RAGと同じ設計思想であり、検索の要否判断・クエリ生成・結果の評価・再検索をLLMが自律的に制御するアーキテクチャである。

## 実装アーキテクチャ（Architecture）

### マルチエージェント構成

Googleのチームは、Agentic RAGを「research department（リサーチ部門）」に例えて6つの専門エージェントで構成している。

```mermaid
graph TD
    U[ユーザークエリ] --> O[Orchestrator / Root Agent]
    O -->|複雑な質問| P[Planner Agent]
    O -->|単純な質問| S[Synthesis Agent]
    P --> QR[Query Rewriter]
    QR --> RA[RAG Agent / Search Fanout]
    RA -->|検索結果| SC[Sufficient Context Agent]
    SC -->|十分| S
    SC -->|不十分 + フィードバック| QR
    S --> R[最終回答]
```

各エージェントの役割は以下の通りである。

| エージェント | 役割 | Zenn記事との対応 |
|---|---|---|
| **Orchestrator** | リクエストの解析、ワンステップかマルチステップかの判断、サブエージェントへの委譲 | `should_continue`条件分岐に相当 |
| **Planner** | 情報経路のマッピング。財務DBを先に調べてからプロジェクト管理ログを検索するなどの順序決定 | クエリ分解（`decompose_query`）に相当 |
| **Query Rewriter** | 1つのリクエストを複数の検索可能なクエリに変換。例: 「Project Xどうなった？」→「Project X Q3ステータスレポート」+「Project Xチームの主要ブロッカー」 | `rewrite_node`に相当 |
| **RAG Agent** | 書き換えられたクエリを検索ソースに並列送信し、スニペットを収集 | `retrieve_node`に相当 |
| **Sufficient Context Agent** | 検索結果の十分性を判定（後述） | `evaluate_node` + `sufficiency_score`に相当 |
| **Synthesis Agent** | コンテキストが十分と判定された後、最終回答を生成 | `generate_node`に相当 |

### ワークフローの具体例

ブログでは臨床シナリオを用いて動作を説明している。医師が退院時処方薬・食事制限・アレルギー反応を問い合わせる場面で、以下の流れが示されている。

1. **Phase 1-2**: Plannerが薬局・栄養・臨床ノートの3領域を特定。RAG Agentが並列検索し、処方薬と食事情報は取得できたがアレルギー情報が見つからない
2. **Phase 3**: Sufficient Context Agentが「アレルギー情報が不足」と判定
3. **Phase 4**: Query Rewriterが「rashes」等の新語で再検索し、アレルギー情報を発見
4. **Phase 5**: 3領域すべてのカバーを確認しループ終了。Synthesis Agentが最終回答を生成

## Sufficient Context Agent（コア研究貢献）

### 設計思想

Sufficient Context Agentは、ブログにおいて「組立ラインの最後に配置された品質管理検査員」に例えられている。回答生成の前に、検索結果が質問に完全に答えるために十分かどうかを判定する。

### 3つの入力

Sufficient Context Agentは以下の3つの入力を評価する。

**1. 検索スニペット（Retrieved Snippets）**: RAG Agentが返したテキストチャンク。必要な事実が含まれているかを確認する。

**2. 中間ドラフト（Intermediate Draft）**: システムが下書き回答を作成し、プロンプト・ドラフト・スニペットを比較して、完全かつ根拠のある回答が可能かを判定する。プロンプトが3項目を要求し、エビデンスが2項目しかカバーしていなければ不十分とフラグを立てる。

**3. 欠落分析（Missing-Pieces Analysis）**: 何が不足しているかを「Reason」と「Feedback」のログとして出力する。例: 「Finding: 処方薬リストと低塩分食事指示を発見。Gap: アレルギー反応・有害事象の情報なし」。

### Zenn記事のsufficiency_scoreとの対応

Zenn記事で解説した自律型RAGでは、`sufficiency_score`（0.0〜1.0の数値）でループ継続を判定する設計を採用している。GoogleのSufficient Context Agentは数値スコアではなく、**構造化されたフィードバック**（Reason + Feedback）で不足情報を明示する方式を採用している点が異なる。

| 比較項目 | Zenn記事の設計 | Googleの設計 |
|---|---|---|
| 判定方式 | 数値スコア（0.0〜1.0） | 構造化フィードバック（Reason + Feedback） |
| ループ終了条件 | `score >= 0.8` or `retry_count >= max_retries` | Sufficient Contextシグナル |
| 不足情報の特定 | `missing`フィールド（テキスト） | 具体的なGap記述 + 次回検索キーワード |
| フォールバック | `recursion_limit`安全弁 | ブログでは未記載 |

ブログでは最大反復回数や停止予算についての記載がない点は留意すべきである。Zenn記事で解説した3段階停止制御（sufficiency_score + max_retries + recursion_limit）のような明示的な安全弁の設計はプロダクション環境では不可欠と考えられる。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

マルチエージェントAgentic RAGをAWS上に構築する場合のトラフィック量別推奨構成を示す。

**トラフィック量別の推奨構成**:

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト | 主要サービス |
|------|--------------|---------|-----------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $80-200 | Lambda + Step Functions + Bedrock + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $500-1,200 | Step Functions + ECS Fargate + Bedrock + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $3,000-7,000 | EKS + Karpenter + EC2 Spot + Bedrock Batch |

**Small構成の詳細** (月額$80-200):
- **Step Functions**: オーケストレーション ($25/月) + **Lambda**: 各エージェント ($30/月)
- **Bedrock**: Claude 3.5 Haiku + Prompt Caching ($100/月)
- **DynamoDB**: On-Demand ($10/月) + **OpenSearch Serverless** ($15/月)

**Medium構成の詳細** (月額$500-1,200):
- **Step Functions Express** ($50/月) + **ECS Fargate**: RAG Agent常駐 ($120/月)
- **Bedrock**: Claude 3.5 Sonnet ($600/月) + **ElastiCache** ($15/月)

**Large構成の詳細** (月額$3,000-7,000):
- **EKS** ($72/月) + **EC2 Spot** g5.xlarge × 2-4台 ($800/月)
- **Bedrock Batch**: 50%割引 ($3,000/月) + **OpenSearch** 3ノード ($500/月)

**コスト削減テクニック**:
- Step Functionsで単純クエリのエージェントスキップ（Planner→Synthesis直行）
- Prompt Caching有効化で30-90%削減、Bedrock Batch APIで50%割引

**コスト試算の注意事項**:
- 上記は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値です
- マルチエージェント構成は単一エージェントより2-3倍のLLM呼び出しが発生するため、Bedrockコストが支配的になります
- 最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認してください

### Terraformインフラコード

**Small構成 (Serverless): Step Functions + Lambda + Bedrock**

```hcl
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "agentic-rag-vpc"
  cidr = "10.0.0.0/16"
  azs  = ["ap-northeast-1a", "ap-northeast-1c"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]

  enable_nat_gateway   = false
  enable_dns_hostnames = true
}

resource "aws_iam_role" "agentic_rag_lambda" {
  name = "agentic-rag-lambda-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "bedrock_invoke" {
  role = aws_iam_role.agentic_rag_lambda.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
      Resource = "arn:aws:bedrock:ap-northeast-1::foundation-model/anthropic.claude-3-5-haiku*"
    }]
  })
}

resource "aws_lambda_function" "sufficient_context_agent" {
  filename      = "sufficient_context.zip"
  function_name = "sufficient-context-agent"
  role          = aws_iam_role.agentic_rag_lambda.arn
  handler       = "index.handler"
  runtime       = "python3.12"
  timeout       = 15
  memory_size   = 1024

  environment {
    variables = {
      BEDROCK_MODEL_ID    = "anthropic.claude-3-5-haiku-20241022-v1:0"
      DYNAMODB_TABLE      = aws_dynamodb_table.context_cache.name
      ENABLE_PROMPT_CACHE = "true"
    }
  }
}

resource "aws_dynamodb_table" "context_cache" {
  name         = "agentic-rag-context-cache"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "query_hash"

  attribute {
    name = "query_hash"
    type = "S"
  }

  ttl {
    attribute_name = "expire_at"
    enabled        = true
  }
}

resource "aws_sfn_state_machine" "agentic_rag" {
  name     = "agentic-rag-orchestrator"
  role_arn = aws_iam_role.step_functions.arn
  # Planner → QueryRewriter → SearchFanout(Parallel: Dense+Sparse)
  # → SufficientContext → Choice(sufficient=true→Synthesis, else→QueryRewriter)
  definition = file("statemachine.asl.json")
}

resource "aws_cloudwatch_metric_alarm" "iteration_count" {
  alarm_name          = "agentic-rag-excessive-iterations"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "ExecutionsSucceeded"
  namespace           = "AWS/States"
  period              = 3600
  statistic           = "Sum"
  threshold           = 500
  alarm_description   = "1時間あたりのステートマシン実行数異常（コスト急増の可能性）"

  dimensions = {
    StateMachineArn = aws_sfn_state_machine.agentic_rag.arn
  }
}
```

Large構成のTerraformコードは、Small構成をベースにEKSモジュール（`terraform-aws-modules/eks/aws ~> 20.0`, cluster_version 1.31）とKarpenter Provisioner（Spot優先、m6i.xlarge/c6i.xlarge、`ttlSecondsAfterEmpty: 60`）を追加する構成となる。AWS Budgets（月額$7,000上限、80%で警告）も設定する。

### セキュリティベストプラクティス

1. **ネットワーク**: EKSは`cluster_endpoint_public_access = false`、Lambda VPC内配置、443のみ開放
2. **認証**: IAM最小権限、Bedrock呼び出しは特定モデルARN限定
3. **シークレット**: Secrets Manager使用、ハードコード禁止、90日ローテーション
4. **監査**: CloudTrail有効化、Step Functions実行ログでエージェント判定根拠を追跡

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:

```sql
-- Sufficient Context Agentの判定分布（1時間単位）
fields @timestamp, sufficient, iteration_count
| stats count(*) as total,
        sum(case when sufficient = true then 1 else 0 end) as sufficient_count,
        avg(iteration_count) as avg_iterations
  by bin(1h)

-- レイテンシ分析: エージェント別P95
fields @timestamp, agent_name, duration_ms
| stats pct(duration_ms, 95) as p95, pct(duration_ms, 99) as p99 by agent_name
```

**CloudWatch アラーム**: `bedrock-agentic-rag-token-spike`（1時間100万トークン超過で通知）と`sufficient-context-false-rate`（不十分率80%超過で通知）を設定する。boto3の`put_metric_alarm`で`Custom/AgenticRAG`名前空間にカスタムメトリクスを送信する構成。

**X-Ray トレーシング**: `aws_xray_sdk`の`patch_all()`でboto3を自動計装し、各エージェント呼び出しに判定結果とメタデータを記録する。

### コスト最適化チェックリスト

**アーキテクチャ選択（トラフィック量で判断）**:
- [ ] ~100 req/日 → Step Functions + Lambda (Serverless) - $80-200/月
- [ ] ~1,000 req/日 → Step Functions + ECS Fargate (Hybrid) - $500-1,200/月
- [ ] 10,000+ req/日 → EKS + Spot Instances (Container) - $3,000-7,000/月

**リソース最適化**:
- [ ] Step Functionsで単純クエリのエージェントスキップ
- [ ] Lambda: エージェント別メモリ最適化、EC2 Spot: 最大90%削減
- [ ] Reserved Instances: 1年コミットで72%削減、夜間スケールダウン

**LLMコスト削減**:
- [ ] Batch API 50%割引、Prompt Caching 30-90%削減
- [ ] モデル選択: Planner→Haiku ($0.25/MTok), Synthesis→Sonnet ($3/MTok)

**監視・アラート**:
- [ ] AWS Budgets 80%警告、Sufficient Context不十分率監視
- [ ] Cost Anomaly Detection、日次コストレポート

**リソース管理**:
- [ ] DynamoDB TTL 24時間、タグ戦略（環境別+エージェント別）
- [ ] ログ30日ローテーション、開発環境夜間停止

## パフォーマンス最適化（Performance）

### FramesQA評価結果

Googleのチームは、FRAMES論文（arXiv 2409.12941）に基づくFramesQAベンチマークで評価を実施したと報告している。

**評価条件**:
- 824クエリ、2,676 PDFドキュメント
- ベースライン: Google RAG Engine（Vanilla RAG）
- 評価指標: LLM-as-a-judge による正解率

**報告された結果**:

| 設定 | 精度 | 備考 |
|------|------|------|
| Cross-corpus（4コーパスから選択） | 90.1% | Planner Agentがコーパス選択 |
| Single-corpus | 未公開（テキスト内） | Cross-corpusと「ほぼ同等」 |
| Vanilla RAG | 未公開（テキスト内） | 図中のみ表示 |

**レイテンシ**: single-corpusとcross-corpusで平均**3%以内**の差に収まったと報告されている。

**「最大34%精度向上」について**: ブログでは「Compared to standard RAG, our framework increases accuracy on factuality datasets by up to 34%」と記載されているが、この数値のベースラインとなるデータセット名やVanilla RAGの具体的な精度は本文中には記載されていない。図表内にのみ含まれている可能性がある。また、「up to」は最大値であり平均的な改善幅ではない点に注意が必要である。

### 評価の限界

- ベースラインはGoogleの自社RAG Engineのみであり、オープンソースのAgentic RAG実装との比較はない
- 精度判定はLLM-as-a-judgeに依存しており、人間評価者との一致率は報告されていない
- 内部エンタープライズデータセットでの結果は定性的記述のみで、定量的な指標は非公開

## 運用での学び（Production Lessons）

### Cross-Corpus Retrievalの実践的意義

Googleのチームは、エンタープライズ環境では各データベースが異なるチームによって管理されていることを強調している。Agentic RAGのPlanner Agentは、質問に対してどのコーパスを検索すべきかを自律的に判断する。FramesQA評価では3つのdistractingデータセットを追加した環境でもsingle-corpus環境とほぼ同等の精度を維持したと報告されている。

### Zenn記事の設計との接続

Zenn記事で構築した契約書検索RAGでは、Qdrantのペイロードフィルタ（`contract_type`、`parties`）で検索対象を絞り込む設計を採用している。これはGoogleのPlannerが複数コーパスから適切なソースを選択する処理と同じ目的を果たしている。

**対応関係**:
- Googleの**Planner Agent**（コーパス選択）≒ Qdrantの**ペイロードフィルタ**（契約種別で絞り込み）
- Googleの**Sufficient Context Agent**（検索ループ制御）≒ Zenn記事の**sufficiency_score + max_retries**
- Googleの**Query Rewriter**（クエリ書き換え）≒ Zenn記事の**rewrite_node**

### 情報の「島」問題への対策

ブログの「islands of data」は契約書検索にも当てはまる。秘密保持義務の範囲を調べるには定義条項・秘密保持条項・例外規定・損害賠償条項を横断的に参照する必要がある。Zenn記事では`decompose_query`で対処するが、GoogleはPlanner + Query Rewriter + Sufficient Contextの3段階で処理する。

## 学術研究との関連（Academic Connection）

### FRAMESベンチマーク

評価に使用されたFramesQAは、Krishna et al.によるFRAMES論文（arXiv 2409.12941）に基づくマルチホップ質問応答ベンチマークである。複数の事実を組み合わせて回答する必要がある質問で構成されており、単一の検索では回答が困難な設計になっている。

### Agentic RAGの学術的位置づけ

Singh et al.のサーベイ論文（arXiv 2501.09136）では、Agentic RAGのアーキテクチャをsingle-agent router、multi-agent、hierarchical、Corrective RAG、Adaptive RAG、graph-basedの6カテゴリに分類している。Googleのアプローチは**multi-agent**カテゴリに該当し、特にSufficient Context Agentの存在が**Corrective RAG**（証拠の十分性を評価して再検索を行う）の要素を含む設計となっている。

## まとめと実践への示唆

Googleのチームが提案するマルチエージェント型Agentic RAGは、単一ステップRAGの限界を6つの専門エージェントの協調動作で克服するアーキテクチャである。特にSufficient Context Agentによる「何が不足しているか」の構造化フィードバックは、Zenn記事のsufficiency_scoreベースの設計に対する別のアプローチとして参考になる。

**実践への示唆**:
- Sufficient Context Agentの導入は、単純なスコア閾値よりも具体的なフィードバックを生成できるが、LLM呼び出しコストが増加する
- Cross-Corpus Retrievalの精度維持（90.1%）は、契約書検索のペイロードフィルタに代わるアプローチとして検討に値する
- ただし、ブログの評価はGoogle自社ベースラインとの比較のみであり、HEROZのAdaptive RAG評価実験のようにコスト・レイテンシのトレードオフを慎重に検証する必要がある

## 参考文献

- **Blog URL**: [Unlocking dependable responses with Gemini Enterprise Agent Platform's Agentic RAG](https://research.google/blog/unlocking-dependable-responses-with-gemini-enterprise-agent-platforms-agentic-rag/)
- **FRAMES Paper**: Krishna, K. et al., "FRAMES: Factuality, Retrieval, And reasoning Measured Evaluation of Systems," arXiv:2409.12941
- **Agentic RAG Survey**: Singh, A. et al., "Agentic Retrieval-Augmented Generation: A Survey on Agentic RAG," arXiv:2501.09136
- **Related Zenn article**: [LangGraph×Qdrant契約書検索の自律型RAG](https://zenn.dev/0h_n0/articles/2e2c9d5a5abf78)
- **Gemini Enterprise Agent Platform docs**: [Cross-Corpus Retrieval](https://cloud.google.com/products/agent-builder)

---

:::message
この記事はAI（Claude Code）により自動生成されました。内容の正確性については複数の情報源で検証していますが、実際の利用時は公式ドキュメントもご確認ください。
:::
