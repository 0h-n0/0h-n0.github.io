---
layout: post
title: "Anthropic Building effective agents 解説：5つのワークフローパターンとACI設計原則"
description: "Anthropicが公開したLLMエージェント構築ガイドを詳細解説。プロンプトチェーン・ルーティング・並列化・オーケストレータ・評価ループの5パターンと実装指針を整理する"
categories: [blog, tech_blog]
tags: [LLM, prompt-chaining, agent, workflow, claude]
date: 2026-12-25 09:00:00 +0900
source_type: tech_blog
source_domain: anthropic.com
source_url: https://www.anthropic.com/engineering/building-effective-agents
zenn_article: 12fc55b77800d3
zenn_url: https://zenn.dev/0h_n0/articles/12fc55b77800d3
math: true
mermaid: true
target_audience: "修士学生レベル"
---

本記事は [Building effective agents](https://www.anthropic.com/engineering/building-effective-agents) の解説記事です。

## ブログ概要

Anthropic の Erik Schluntz と Barry Zhang が2024年12月に公開した「Building effective agents」は、LLM を活用したエージェントシステムの構築指針をまとめたエンジニアリングガイドである。著者らは、顧客との協業経験に基づき、エージェントシステムを **ワークフロー**（事前定義された固定パス）と **エージェント**（LLM が動的に判断するパス）に分類し、前者の中で5つのワークフローパターンを体系化している。ガイド全体を通じて「最もシンプルな解決策から始め、必要な場合にのみ複雑化する」という原則が繰り返し強調されている。

この記事は [Zenn記事: プロンプトチェーン設計パターン：LLMタスク分解×ゲート検証×コスト最適化の実装手法](https://zenn.dev/0h_n0/articles/12fc55b77800d3) の深掘りです。

## 情報源

- **種別**: 企業テックブログ
- **URL**: [https://www.anthropic.com/engineering/building-effective-agents](https://www.anthropic.com/engineering/building-effective-agents)
- **組織**: Anthropic
- **著者**: Erik Schluntz, Barry Zhang
- **発表日**: 2024年12月19日

## 技術的背景

### なぜワークフローパターンが必要か

LLM アプリケーション開発において、単一のプロンプトに複雑なタスクを詰め込むアプローチには限界がある。著者らは、多くのアプリケーションでは検索と文脈内例示による単一 LLM 呼び出しの最適化で十分だと述べた上で、タスクが複雑になった場合の段階的な複雑化の道筋として5つのパターンを提示している。

ガイドでは、エージェントシステムの基本構成要素として **Augmented LLM**（拡張LLM）を定義している。これは素のLLMに検索（Retrieval）、ツール呼び出し、メモリを統合したものであり、LLM 自身が検索クエリを生成し、ツールを選択し、何を記憶するかを決定する。著者らは、各機能をユースケースに合わせて調整し、クリーンで十分にドキュメント化されたインターフェースを提供することを推奨している。外部ツール接続の標準化手段として Model Context Protocol（MCP）も紹介されている。

### ワークフローとエージェントの区別

著者らは「エージェント」という用語が業界で多義的に使われていることを認めた上で、以下の区別を導入している。

- **ワークフロー**: LLM とツールが事前定義されたコードパスに沿って制御される。予測可能性と一貫性が必要な場合に適する
- **エージェント**: LLM が自らのプロセスとツール使用を動的に決定する。柔軟性が必要な場合に適する

この区別は設計判断の起点となる。サブタスクが事前に決まるならワークフロー、実行時に動的に決まるならエージェントを選択するのが基本方針である。

## 実装アーキテクチャ：5つのワークフローパターン

### パターン1: プロンプトチェーン（Prompt Chaining）

タスクを固定されたステップの列に分解し、各 LLM 呼び出しが前の呼び出しの出力を処理する。ステップ間にプログラム的な「ゲート」チェックを挿入できる点が特徴である。

**使いどころ**: タスクが固定サブタスクに分解可能で、レイテンシを許容して精度を高めたい場合。

著者らが挙げる例:
- マーケティングコピーを生成し、その後翻訳する
- ドキュメントのアウトラインを作成し、基準に照らしてチェックし、本文を執筆する

**トレードオフ**: 各呼び出しがより簡単なタスクを処理するため精度は向上するが、呼び出し回数に比例してレイテンシが増加する。

```mermaid
graph LR
    A[入力] --> B[ステップ1: 分類]
    B --> C{ゲート検証}
    C -->|PASS| D[ステップ2: 生成]
    C -->|FAIL| E[エラー処理]
    D --> F[ステップ3: 品質チェック]
    F --> G[出力]
```

### パターン2: ルーティング（Routing）

入力を分類し、専用のフォローアップ処理（個別のプロンプト、ツール、プロセス）に振り分ける。関心の分離が動機であり、一つの入力タイプの最適化が他のタイプの性能を損なうことを防ぐ。

**使いどころ**: 明確に異なるカテゴリが存在し、それぞれ個別に処理したほうが精度が出る場合。分類器は LLM でも従来の分類モデルでもよい。

著者らが挙げる例:
- カスタマーサービスのクエリを一般・返金・技術サポートに振り分ける
- 簡単な質問を安価な小型モデル（Claude Haiku）に、難しい質問を高性能モデル（Claude Sonnet）に振り分ける

**コスト最適化の要点**: 一般的なカスタマーサポートでは問い合わせの多くが「簡単」に分類される傾向がある。Haiku クラスのモデルは Sonnet クラスと比較して入力トークン単価が大幅に低いため、ルーティングによる大幅なコスト削減が見込める。ただし、比率はドメインとタスクに依存するため、実際のクエリ分布を計測してから見積もる必要がある。

### パターン3: 並列化（Parallelization）

2つのバリエーションがある。

- **セクショニング（Sectioning）**: 独立したサブタスクを同時に実行する
- **ボーティング（Voting）**: 同一タスクを複数回実行し、多様な出力を得る

**使いどころ**: 速度向上が必要な場合、または複数の視点や試行で信頼性を高めたい場合。

著者らが挙げる例:
- ガードレールモデルがユーザー入力をスクリーニングしつつ、別のモデルがコア応答を処理する（1つの呼び出しで両方を行うより精度が高いと著者らは述べている）
- 複数のプロンプトでコードの脆弱性をレビューし、問題をフラグする

**処理速度**: $n$ 個の評価観点を並列実行した場合、合計レイテンシは $\max(t_1, t_2, \dots, t_n)$ に短縮される。逐次実行の $\sum_{i=1}^{n} t_i$ と比較して大幅な改善が見込める。

### パターン4: オーケストレータ・ワーカー（Orchestrator-Workers）

中央の LLM がタスクを動的に分解し、ワーカー LLM にサブタスクを委譲し、結果を統合する。

**並列化との違い**: サブタスクが事前定義されていない点が決定的に異なる。オーケストレータが入力に応じてサブタスクを決定する。

**使いどころ**: サブタスクが予測できない複雑なタスク。

著者らが挙げる例:
- コーディング製品でリクエストごとに変更が必要なファイル数と内容が異なるケース
- 複数の情報源から情報を収集・分析する検索タスク

### パターン5: 評価ループ（Evaluator-Optimizer）

ある LLM 呼び出しが応答を生成し、別の LLM 呼び出し（または同一モデルの別プロンプト）が評価・フィードバックし、改善を繰り返す。

**使いどころ**: 明確な評価基準があり、反復改善が測定可能な価値を加える場合。著者らは2つの適合サインを挙げている。(1) 人間がフィードバックを提供した場合に LLM の応答が明らかに改善される、(2) LLM 自身がそのようなフィードバックを生成できる。

著者らが挙げる例:
- 文芸翻訳で、評価者が最初のパスで見逃したニュアンスを批評する
- マルチラウンド検索で、評価者が追加検索の要否を判断する

### パターン選択の判断基準

| 判断軸 | 推奨パターン |
|--------|-------------|
| サブタスクが事前に決まる + 逐次実行 | プロンプトチェーン |
| 入力に応じて処理を分岐 | ルーティング |
| 独立サブタスクの同時実行 | 並列化 |
| サブタスクが動的に決まる | オーケストレータ |
| 反復改善で品質向上 | 評価ループ |

### エージェントの設計指針

ワークフローパターンだけでは対処できないオープンエンドな問題には、エージェントが適する。著者らはエージェント設計の3原則を述べている。

1. **シンプルさ**: エージェントの設計を簡素に保つ
2. **透明性**: エージェントの計画ステップを明示的に表示する
3. **ACI（Agent-Computer Interface）の慎重な設計**: ツールのドキュメントとテストを徹底する

エージェントはコストが高く、エラーが累積するリスクがあるため、サンドボックス環境での広範なテストと適切なガードレールが推奨されている。停止条件（最大反復回数など）の設定も重要であると著者らは述べている。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

ブログで紹介されているワークフローパターンをAWS上で実装する際のトラフィック量別推奨構成を以下に示す。

**トラフィック量別の推奨構成**:

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト | 主要サービス |
|------|--------------|---------|-----------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $50-150 | Lambda + Bedrock + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $300-800 | Lambda + ECS Fargate + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $2,000-5,000 | EKS + Karpenter + EC2 Spot |

**Small構成の詳細** (月額$50-150):
- **Lambda**: 1GB RAM, 60秒タイムアウト ($20/月)
- **Bedrock**: Claude Haiku（ルーティング用）+ Sonnet（生成用）($80/月)
- **DynamoDB**: On-Demand、プロンプトキャッシュ用 ($10/月)
- **Step Functions**: ワークフロー制御（チェーン・並列化パターンに最適）($5/月)
- **CloudWatch**: 基本監視 ($5/月)

**Medium構成の詳細** (月額$300-800):
- **Lambda**: イベントトリガー処理 ($50/月)
- **ECS Fargate**: 0.5 vCPU, 1GB RAM × 2タスク、オーケストレータ常駐 ($120/月)
- **Bedrock**: Haiku + Sonnet、Batch API活用 ($400/月)
- **ElastiCache Redis**: cache.t3.micro、ルーティング結果キャッシュ ($15/月)
- **Step Functions**: Express Workflows ($20/月)

**Large構成の詳細** (月額$2,000-5,000):
- **EKS**: コントロールプレーン ($72/月)
- **EC2 Spot Instances**: g5.xlarge × 2-4台 (平均$800/月)
- **Karpenter**: 自動スケーリング（追加コストなし）
- **Bedrock Batch**: 50%割引活用 ($2,000/月)
- **S3**: プロンプトキャッシュストレージ ($20/月)
- **CloudWatch + X-Ray**: 詳細監視 ($100/月)

**コスト削減テクニック**:
- Spot Instances使用で最大90%削減（EKS + Karpenter）
- Bedrock Batch API使用で50%削減（非リアルタイム処理）
- Prompt Caching有効化で30-90%削減（システムプロンプト固定部分）
- ルーティングパターンで安価なモデルにトラフィックを振り分け

**コスト試算の注意事項**:
上記は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値である。実際のコストはトラフィックパターン、リージョン、バースト使用量により変動する。最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認されたい。

### Terraformインフラコード

**Small構成 (Serverless): Lambda + Step Functions + Bedrock**

```hcl
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "llm-workflow-vpc"
  cidr = "10.0.0.0/16"
  azs  = ["ap-northeast-1a", "ap-northeast-1c"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]

  enable_nat_gateway   = false
  enable_dns_hostnames = true
}

resource "aws_iam_role" "lambda_workflow" {
  name = "lambda-workflow-role"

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
  role = aws_iam_role.lambda_workflow.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
      Resource = [
        "arn:aws:bedrock:ap-northeast-1::foundation-model/anthropic.claude-3-5-haiku*",
        "arn:aws:bedrock:ap-northeast-1::foundation-model/anthropic.claude-sonnet*"
      ]
    }]
  })
}

resource "aws_lambda_function" "chain_step" {
  filename      = "chain_step.zip"
  function_name = "workflow-chain-step"
  role          = aws_iam_role.lambda_workflow.arn
  handler       = "index.handler"
  runtime       = "python3.12"
  timeout       = 60
  memory_size   = 1024

  environment {
    variables = {
      ROUTER_MODEL_ID = "anthropic.claude-3-5-haiku-20241022-v1:0"
      MAIN_MODEL_ID   = "anthropic.claude-sonnet-4-5-20250514-v1:0"
      DYNAMODB_TABLE  = aws_dynamodb_table.workflow_cache.name
    }
  }
}

resource "aws_dynamodb_table" "workflow_cache" {
  name         = "workflow-prompt-cache"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "prompt_hash"

  attribute {
    name = "prompt_hash"
    type = "S"
  }

  ttl {
    attribute_name = "expire_at"
    enabled        = true
  }
}

resource "aws_cloudwatch_metric_alarm" "lambda_cost" {
  alarm_name          = "workflow-lambda-cost-spike"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "Duration"
  namespace           = "AWS/Lambda"
  period              = 3600
  statistic           = "Sum"
  threshold           = 100000
  alarm_description   = "Lambda実行時間異常（コスト急増の可能性）"

  dimensions = {
    FunctionName = aws_lambda_function.chain_step.function_name
  }
}
```

**Large構成 (Container): EKS + Karpenter + Spot Instances**

```hcl
module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.0"

  cluster_name    = "workflow-orchestrator"
  cluster_version = "1.31"
  vpc_id          = module.vpc.vpc_id
  subnet_ids      = module.vpc.private_subnets

  cluster_endpoint_public_access = true
  enable_cluster_creator_admin_permissions = true
}

resource "kubectl_manifest" "karpenter_node_pool" {
  yaml_body = <<-YAML
    apiVersion: karpenter.sh/v1
    kind: NodePool
    metadata:
      name: spot-pool
    spec:
      template:
        spec:
          requirements:
            - key: karpenter.sh/capacity-type
              operator: In
              values: ["spot"]
            - key: node.kubernetes.io/instance-type
              operator: In
              values: ["m5.xlarge", "m5.2xlarge"]
      disruption:
        consolidationPolicy: WhenEmptyOrUnderutilized
        consolidateAfter: 30s
  YAML
}
```

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:

```sql
-- ワークフローパターン別のレイテンシ分析
fields @timestamp, workflow_pattern, duration_ms, model_id
| stats avg(duration_ms) as avg_latency,
        pct(duration_ms, 95) as p95,
        pct(duration_ms, 99) as p99
  by workflow_pattern, bin(5m)

-- ルーティング分岐比率の監視
fields @timestamp, route_decision, model_id
| stats count(*) as request_count by route_decision
| sort request_count desc
```

**CloudWatch アラーム（Python）**:

```python
import boto3

cloudwatch = boto3.client('cloudwatch')

cloudwatch.put_metric_alarm(
    AlarmName='bedrock-token-spike',
    ComparisonOperator='GreaterThanThreshold',
    EvaluationPeriods=1,
    MetricName='TokenUsage',
    Namespace='AWS/Bedrock',
    Period=3600,
    Statistic='Sum',
    Threshold=500000,
    ActionsEnabled=True,
    AlarmActions=['arn:aws:sns:ap-northeast-1:123456789:cost-alerts'],
    AlarmDescription='Bedrockトークン使用量異常'
)
```

**X-Ray トレーシング設定**:

```python
from aws_xray_sdk.core import xray_recorder, patch_all

patch_all()

@xray_recorder.capture('workflow_step')
def execute_chain_step(step_name: str, prompt: str, model_id: str) -> str:
    """ワークフローの1ステップを実行しトレースする"""
    xray_recorder.put_annotation('step', step_name)
    xray_recorder.put_annotation('model', model_id)
    xray_recorder.put_metadata('prompt_length', len(prompt))

    response = bedrock.invoke_model(
        modelId=model_id,
        body=json.dumps({'prompt': prompt})
    )

    xray_recorder.put_metadata('token_count', response['usage']['total_tokens'])
    return response
```

### コスト最適化チェックリスト

**アーキテクチャ選択**:
- [ ] ~100 req/日 → Lambda + Step Functions (Serverless) - $50-150/月
- [ ] ~1,000 req/日 → ECS Fargate + Step Functions (Hybrid) - $300-800/月
- [ ] 10,000+ req/日 → EKS + Spot Instances (Container) - $2,000-5,000/月

**リソース最適化**:
- [ ] EC2: Spot Instances優先（Karpenter自動管理）
- [ ] Reserved Instances: 1年コミットで最大72%削減
- [ ] Lambda: メモリサイズ最適化（CloudWatch Insights分析）
- [ ] ECS/EKS: アイドルタイムのスケールダウン（夜間0台）
- [ ] Step Functions: Express Workflows で短時間ワークフローのコスト削減

**LLMコスト削減**:
- [ ] ルーティングパターン: 簡単なタスクをHaikuに振り分け
- [ ] Bedrock Batch API: 50%割引（非リアルタイム処理）
- [ ] Prompt Caching: 30-90%削減（システムプロンプト固定）
- [ ] トークン数制限: max_tokens設定で過剰生成防止
- [ ] 評価ループ: 最大反復回数を設定しコスト暴走防止

**監視・アラート**:
- [ ] AWS Budgets: 月額予算設定（80%で警告、100%でアラート）
- [ ] CloudWatch アラーム: トークン使用量スパイク検知
- [ ] Cost Anomaly Detection: 自動異常検知
- [ ] 日次コストレポート: SNS/Slackへ自動送信

**リソース管理**:
- [ ] 未使用リソース削除: Lambda Insights, Trusted Advisor活用
- [ ] タグ戦略: ワークフローパターン別コスト可視化
- [ ] ライフサイクルポリシー: S3キャッシュ自動削除（30日）
- [ ] 開発環境: 夜間停止（ECS Auto Start/Stop）

## パフォーマンス最適化

著者らはパフォーマンスに関して、エージェントシステムはレイテンシとコストを対価にしてタスク性能を向上させるトレードオフ構造であると繰り返し述べている。

**レイテンシ削減の実践的アプローチ**:

1. **チェーンの並列化**: 独立ステップを特定し、並列化パターンに移行する。$n$ ステップの逐次チェーンを $k$ 並列グループに再構成すると、理論レイテンシは $\sum t_i$ から $\sum_{j=1}^{k} \max_{i \in G_j}(t_i)$ に短縮される
2. **ゲート検証の軽量化**: 全ステップで LLM 判定するのではなく、スキーマ検証やルールベースチェックをプログラム的に行い、LLM 判定は重要ステップのみに限定する
3. **モデルルーティング**: 分類・ルーティング自体は Haiku クラスの軽量モデルで十分であり、分類器に高性能モデルを使うとルーティングのコスト削減効果が薄れる

## 運用での学び

### ACI（Agent-Computer Interface）設計

著者らは、ツールのドキュメントとテストにプロンプトエンジニアリングと同等以上の労力を費やすべきだと述べている。SWE-bench の事例では、チームはプロンプト全体よりもツール設計に多くの時間を費やしたとのことである。

**具体的な教訓**:
- モデルがルートディレクトリを離れた後に相対パスを誤る問題が発生 → 絶対パスを要求するよう変更したところ、エラーが解消された
- パラメータ名や説明文をリネーム・リライトし、ジュニア開発者にとって明らかに使えるレベルのドキュメントにする
- 「ポカヨケ」の発想でツール引数を設計し、誤用を構造的に困難にする

### フレームワーク選択の注意

著者らは、Claude Agent SDK、AWS Strands Agents SDK などのフレームワークの利点（LLM 呼び出し、ツール定義・パース、チェーン構築の簡素化）を認めた上で、以下の注意を述べている。

- 抽象化レイヤーがプロンプトと応答を覆い隠し、デバッグを困難にする
- 不必要な複雑さを追加する誘惑がある
- 推奨: まず LLM API を直接呼び出して実装する。多くのパターンは数行のコードで実装可能。フレームワークを使う場合も内部の仕組みを理解する

著者らは、内部動作の誤解がよくある顧客エラーの原因であるとも述べている。

## 学術研究との関連

ブログで紹介されるワークフローパターンは、学術研究でも活発に研究されている分野と対応する。

- **プロンプトチェーン / タスク分解**: Chain-of-Thought（Wei et al., 2022）やLeast-to-Most Prompting（Zhou et al., 2022）など、タスク分解の研究と対応する
- **ルーティング / モデル選択**: Dekoninck et al.（2024, arXiv:2410.10347）はルーティングとカスケーディングの統合最適化を理論的に定式化している
- **自己修正 / 評価ループ**: Kamoi et al.（2024, TACL）のサーベイでは、プロンプトのみの自己修正の有効性には限界があり、外部フィードバックが重要と報告されている
- **マルチエージェントワークフロー**: Cadet et al.（2026, arXiv:2610.31709）はワークフロー設計空間を体系分析し、SharedMemoryがDebateより高精度と報告している

## まとめと実践への示唆

Anthropicの「Building effective agents」ガイドの核心は「シンプルさ」である。著者らは、成功とは最も洗練されたシステムを構築することではなく、ニーズに合った適切なシステムを構築することだと述べている。

**実践への示唆**:
- まず単一 LLM 呼び出しを最適化する。検索と文脈内例示で十分な精度が出るケースは多い
- 複雑化が必要な場合、5つのパターンからタスク特性に合ったものを選択する
- コスト管理にはルーティングパターンが有効だが、まずは全ステップを同一モデルで実装し、ボトルネックから段階的に軽量モデルに切り替える
- ツール設計（ACI）にプロンプト設計と同等の工数をかける
- エージェントシステムはサンドボックスでの広範なテストを経てからプロダクションに投入する

## 参考文献

- **Blog URL**: [Building effective agents - Anthropic Engineering](https://www.anthropic.com/engineering/building-effective-agents)
- **Related Zenn article**: [プロンプトチェーン設計パターン：LLMタスク分解×ゲート検証×コスト最適化の実装手法](https://zenn.dev/0h_n0/articles/12fc55b77800d3)
- Wei, J. et al. (2022). Chain-of-Thought Prompting Elicits Reasoning in Large Language Models. NeurIPS 2022.
- Zhou, D. et al. (2022). Least-to-Most Prompting Enables Complex Reasoning in Large Language Models. ICLR 2023.
- Dekoninck, J. et al. (2024). A Unified Approach to Routing and Cascading for LLMs. arXiv:2410.10347.
- Kamoi, R. et al. (2024). When Can LLMs Actually Correct Their Own Mistakes? TACL 2024.
