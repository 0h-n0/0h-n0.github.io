---
layout: post
title: "Chroma Research: 自社データで構築する生成型Embeddingベンチマーク"
description: "Chromaが提唱するGenerative Benchmarkingを解説。LLMジャッジとコンテキスト付きクエリ生成で自社データからの評価セット構築手法を詳述"
categories: [blog, tech_blog]
tags: [embedding, benchmark, evaluation, Chroma, generative-benchmarking, rag]
date: 2026-12-15 13:00:00 +0900
source_type: tech_blog
source_domain: research.trychroma.com
source_url: https://research.trychroma.com/generative-benchmarking
zenn_article: 0e30287e5aa2ab
zenn_url: https://zenn.dev/0h_n0/articles/0e30287e5aa2ab
math: true
mermaid: true
target_audience: "修士学生レベル"
---

## ブログ概要（Summary）

本記事は [Chroma Technical Report: Generative Benchmarking](https://research.trychroma.com/generative-benchmarking)（2025年4月公開、Kelly Hong, Anton Troynikov, Jeff Huber (Chroma) および Morgan McGuire (Weights & Biases) 著）の解説記事です。

Chromaチームは、MTEBやBEIRなどの公開ベンチマークがモデル選定に不十分である問題に対し、**自社データから評価セットを自動生成する手法「Generative Benchmarking」**を提案しています。LLMジャッジによるドキュメントフィルタリングとコンテキスト付きクエリ生成を組み合わせ、本番環境のクエリ分布を再現する評価セットを構築します。Weights & Biasesの本番データ（WandBot）での検証により、MTEBのランキングと自社データでのランキングが逆転するケースが確認されたと報告されています。

この記事は [Zenn記事: Embeddingモデル精度評価の盲点：RTEB・HUME・自社ベンチマークで本番品質を検証する](https://zenn.dev/0h_n0/articles/0e30287e5aa2ab) の深掘りです。

## 情報源

- **種別**: 企業テックブログ（Chroma Research Technical Report）
- **URL**: [https://research.trychroma.com/generative-benchmarking](https://research.trychroma.com/generative-benchmarking)
- **組織**: Chroma（ベクトルデータベース開発元）+ Weights & Biases
- **著者**: Kelly Hong, Anton Troynikov, Jeff Huber, Morgan McGuire
- **発表日**: 2025年4月7日
- **関連リソース**: [GitHub: chroma-core/generative-benchmarking](https://github.com/chroma-core/generative-benchmarking)（MIT License）

## 技術的背景（Technical Background）

### 公開ベンチマークの3つの限界

Chromaチームは、MTEB・BEIRなどの公開ベンチマークに以下の限界があると指摘しています。

1. **データの汎用性**: 公開データセットはドメイン特化のユースケースを反映しない。たとえばMTEBの法律ドキュメントタスクは、ある企業の契約書検索とは異なる分布を持つ
2. **クエリの人工性**: 公開ベンチマークのクエリは整った質問文が多い。本番環境のユーザーは曖昧・不完全・平叙文形式のクエリを入力する
3. **データ汚染**: Embeddingモデルの学習コーパスに公開ベンチマークのデータが含まれている可能性があり、スコアが検索能力ではなく記憶力を測定している恐れがある

Kelly Hong氏は講演（Jason Liu Blog, 2025年9月）で「公開ベンチマークで良い性能を示しても、あなたの本番パイプラインでも良い性能が出る保証はない」と述べています。

### 既存の合成評価手法との違い

RAGASやAIR-Benchなど既存の合成評価セット生成手法は**多様性（diversity）**を最適化しますが、Chromaチームは**代表性（representativeness）**こそが重要であると主張しています。生成されたクエリが本番のユーザークエリと同じ分布・難易度を持つことが、信頼性のある評価の前提条件であるという立場です。

InParsやPromptaGatorなどの合成データ手法はリトリーバーの**訓練**を目的としており、**評価**には適していないとも指摘されています。

## 実装アーキテクチャ（Architecture）

### Generative Benchmarkingの全体フロー

```mermaid
graph TD
    A[自社ドキュメント<br/>コーパス] --> B[ドキュメント<br/>フィルタリング]
    B --> C[人手ラベル<br/>約300件で校正]
    C --> D[LLMジャッジ<br/>3基準判定]
    D --> E[フィルタ済み<br/>ドキュメント]
    E --> F[コンテキスト付き<br/>クエリ生成]
    G[アプリ説明 +<br/>実クエリ例5-7件] --> F
    F --> H[評価用<br/>クエリ-ドキュメントペア]
    H --> I[複数モデルで<br/>検索実行]
    I --> J[Recall@K /<br/>NDCG@10で比較]
```

レポートは2つのフェーズで構成されています。

### Phase 1: 公開データセットでの手法検証

**目的**: 生成クエリが公開ベンチマークのモデルランキングを再現するかを検証する。

**ナイーブ生成の問題点**: Claude 3.5 Sonnet（`claude-3-5-sonnet-20241022`）でドキュメントから単純にクエリを生成すると、既存のground-truthクエリとほぼ同一のクエリが生成されるとChromaチームは報告しています。Wikipedia（英語）データセットでは、生成クエリとground-truthクエリの**11.91%がコサイン類似度0.9超**、**65.89%が0.6-0.9の範囲**でした（text-embedding-3-smallによる計測）。

具体例として、ground-truth "Where was the movie Deliverance filmed?" に対し、生成クエリは "Where was the film Deliverance shot?" で類似度0.973を示したと報告されています。これはLLMが公開データセットのクエリを「記憶」していることを示唆します。

**Distinct生成**: ground-truthクエリを「生成してはいけない例」として与えることで、平均類似度がWikipedia（英語）で0.716→0.628に低下し、より独立したクエリが生成されるとChromaチームは述べています。

**代表性の検証**: Distinct生成クエリでRecall@10を測定した結果、5つのモデル間のランキング順位は保存されました。たとえばWikipedia（英語）では、voyage-3-largeのRecall@10はground-truth 0.983に対し生成クエリ0.968、all-MiniLM-L6-v2はground-truth 0.962に対し生成クエリ0.957と報告されています。

### Phase 2: 本番データ（WandBot）での検証

**データ**: Weights & Biasesの技術サポートボット「WandBot」の本番データを使用。

| 項目 | 値 |
|------|------|
| ドキュメント数（全体） | 13,319チャンク |
| フィルタ後ドキュメント数 | 8,490チャンク |
| 本番クエリ数（重複排除後） | 2,003件 |
| 人手ラベル付きクエリ数 | 693件 |
| 関連ドキュメントあり | 560件 |
| 真の陰性（関連なし） | 133件 |
| 偽陰性（手動検索で発見） | 76件 |

**ドキュメントフィルタリング**: LLMジャッジ（Claude 3.5 Sonnet）が各ドキュメントを以下の3基準で判定します。

1. **Relevance（関連性）**: W&B Q&Aボット構築時にユーザーが検索しそうか
2. **Completeness（完全性）**: クエリに回答できる情報を含むか（導入文だけではないか）
3. **Intent（意図適合）**: ML/W&Bに関するユーザーの情報ニーズに合致するか

3基準中2基準を満たせばパスとします。人手ラベル（250ドキュメント）との一致度は、**初期46%から5回のイテレーションで75.2%**に改善されたと報告されています。基準別では、Relevance 64%、Completeness 65.6%、Intent 56.8%です。

**コンテキスト付きクエリ生成**: 以下の要素をプロンプトに含めて生成します。

- アプリケーションの説明（例: 「Weights & BiasesのMLプラットフォームのサポートボット」）
- 実際のユーザークエリ例（5-7件程度）
- 「例と同じスタイルで生成し、例を繰り返さない」という指示

ナイーブ生成では「What is the purpose of artifact versioning in Weights & Biases?」のように整った質問が生成されますが、コンテキスト付き生成では本番に近い「artifact versioning not working」のようなクエリが生成されるとKelly Hong氏は説明しています。

### WandBotでの検索性能比較

レポートに掲載された主要結果（Table、WandBotデータセット）:

| モデル | クエリ種別 | Recall@10 | NDCG@10 | Precision@10 |
|--------|-----------|-----------|---------|-------------|
| text-embedding-3-small | Ground truth | 0.439 | 0.282 | 0.044 |
| text-embedding-3-small | 生成 | 0.530 | 0.397 | 0.053 |
| text-embedding-3-large | Ground truth | 0.552 | 0.356 | 0.055 |
| text-embedding-3-large | 生成 | 0.602 | 0.454 | 0.060 |
| jina-embeddings-v3 | Ground truth | 0.511 | 0.341 | 0.051 |
| jina-embeddings-v3 | 生成 | 0.532 | 0.389 | 0.053 |
| voyage-3-large | Ground truth | 0.670 | 0.402 | 0.067 |
| voyage-3-large | 生成 | 0.679 | 0.512 | 0.068 |

Chromaチームは、生成クエリが**絶対値ではground-truthより高スコア**になる傾向がある一方、**モデル間の相対的なランキングは保存される**と述べています。クエリ-ドキュメント類似度分布のKLダイバージェンスは、コンテキスト付き生成で0.159、ナイーブ生成で0.207であり、コンテキスト付きの方がground-truthに近い分布を示したと報告されています。

### MTEBとの順位逆転

レポートの中核的な発見として、**jina-embeddings-v3はMTEBの全英語タスクでtext-embedding-3-largeを上回るが、WandBotではtext-embedding-3-largeの方が高い検索性能を示した**とChromaチームは報告しています。具体的なMTEBスコアは掲載されていませんが、公開ベンチマークの順位が特定の本番ユースケースに転移しないことの実例として示されています。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

Generative Benchmarkingパイプラインをエンベディング評価基盤としてAWSに構築する場合の推奨構成です。

**トラフィック量別の推奨構成**:

| 規模 | 評価頻度 | 推奨構成 | 月額コスト | 主要サービス |
|------|---------|---------|-----------|------------|
| **Small** | 月1回・モデル3種 | Serverless | $30-80 | Lambda + Bedrock + S3 |
| **Medium** | 週1回・モデル5種 | Hybrid | $200-500 | Step Functions + Lambda + Bedrock |
| **Large** | 日次・モデル10種 | Container | $1,000-3,000 | ECS Fargate + Bedrock Batch |

**Small構成の詳細**（月額$30-80）:
- **Lambda**: ドキュメントフィルタリング + クエリ生成（1GB RAM, 5分タイムアウト、$10/月）
- **Bedrock**: Claude 3.5 Haiku（ジャッジ）+ Embedding API（$40/月）
- **S3**: コーパス・評価セット・結果保存（$2/月）
- **DynamoDB**: 評価結果メタデータ（On-Demand、$3/月）

**Medium構成の詳細**（月額$200-500）:
- **Step Functions**: パイプラインオーケストレーション（$10/月）
- **Lambda**: 並列ドキュメント処理（$30/月）
- **Bedrock**: Claude 3.5 Sonnet（ジャッジ・生成）+ 複数Embedding API（$300/月）
- **S3 + Athena**: 結果分析（$20/月）

**Large構成の詳細**（月額$1,000-3,000）:
- **ECS Fargate**: バッチ評価ワーカー 0.5vCPU×4タスク（$100/月）
- **Bedrock Batch API**: 50%割引で大量推論（$1,500/月）
- **OpenSearch Serverless**: ベクトル検索インデックス（$500/月）
- **EventBridge**: 定期実行スケジュール（$5/月）

**コスト試算の注意事項**:
- 上記は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値です
- 実際のコストはドキュメント数、クエリ生成数、評価モデル数により大きく変動します
- 最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認してください

### Terraformインフラコード

**Small構成（Serverless）: Lambda + Bedrock + S3**

```hcl
# --- S3バケット（コーパス・評価セット保存） ---
resource "aws_s3_bucket" "eval_data" {
  bucket = "embedding-eval-benchmark-data"
}

resource "aws_s3_bucket_server_side_encryption_configuration" "eval_data" {
  bucket = aws_s3_bucket.eval_data.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "aws:kms"
    }
  }
}

# --- IAMロール（最小権限） ---
resource "aws_iam_role" "eval_lambda" {
  name = "eval-benchmark-lambda-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "eval_permissions" {
  role = aws_iam_role.eval_lambda.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["bedrock:InvokeModel"]
        Resource = "arn:aws:bedrock:ap-northeast-1::foundation-model/*"
      },
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject"]
        Resource = "${aws_s3_bucket.eval_data.arn}/*"
      },
      {
        Effect   = "Allow"
        Action   = ["dynamodb:PutItem", "dynamodb:Query"]
        Resource = aws_dynamodb_table.eval_results.arn
      }
    ]
  })
}

# --- Lambda関数（評価パイプライン） ---
resource "aws_lambda_function" "eval_pipeline" {
  filename      = "eval_pipeline.zip"
  function_name = "embedding-eval-pipeline"
  role          = aws_iam_role.eval_lambda.arn
  handler       = "handler.main"
  runtime       = "python3.12"
  timeout       = 300
  memory_size   = 1024

  environment {
    variables = {
      S3_BUCKET      = aws_s3_bucket.eval_data.bucket
      DYNAMODB_TABLE = aws_dynamodb_table.eval_results.name
      JUDGE_MODEL_ID = "anthropic.claude-3-5-haiku-20241022-v1:0"
    }
  }
}

# --- DynamoDB（評価結果） ---
resource "aws_dynamodb_table" "eval_results" {
  name         = "embedding-eval-results"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "eval_run_id"
  range_key    = "model_name"

  attribute {
    name = "eval_run_id"
    type = "S"
  }
  attribute {
    name = "model_name"
    type = "S"
  }

  ttl {
    attribute_name = "expire_at"
    enabled        = true
  }
}

# --- CloudWatchアラーム ---
resource "aws_cloudwatch_metric_alarm" "eval_errors" {
  alarm_name          = "eval-pipeline-errors"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "Errors"
  namespace           = "AWS/Lambda"
  period              = 3600
  statistic           = "Sum"
  threshold           = 3
  alarm_description   = "評価パイプラインのエラー検知"

  dimensions = {
    FunctionName = aws_lambda_function.eval_pipeline.function_name
  }
}
```

**Large構成（Container）: ECS Fargate + Bedrock Batch + Step Functions**

```hcl
# --- Step Functions（パイプラインオーケストレーション） ---
resource "aws_sfn_state_machine" "eval_pipeline" {
  name     = "embedding-eval-pipeline"
  role_arn = aws_iam_role.step_functions.arn

  definition = jsonencode({
    StartAt = "FilterDocuments"
    States = {
      FilterDocuments = {
        Type     = "Task"
        Resource = "arn:aws:states:::ecs:runTask.sync"
        Next     = "GenerateQueries"
      }
      GenerateQueries = {
        Type     = "Task"
        Resource = "arn:aws:states:::ecs:runTask.sync"
        Next     = "RunEvaluation"
      }
      RunEvaluation = {
        Type = "Map"
        Iterator = {
          StartAt = "EvaluateModel"
          States = {
            EvaluateModel = {
              Type     = "Task"
              Resource = "arn:aws:states:::ecs:runTask.sync"
              End      = true
            }
          }
        }
        Next = "AggregateResults"
      }
      AggregateResults = {
        Type     = "Task"
        Resource = aws_lambda_function.aggregate.arn
        End      = true
      }
    }
  })
}

# --- ECS Fargate（バッチ評価ワーカー） ---
resource "aws_ecs_task_definition" "eval_worker" {
  family                   = "eval-worker"
  requires_compatibilities = ["FARGATE"]
  network_mode             = "awsvpc"
  cpu                      = 512
  memory                   = 1024
  execution_role_arn       = aws_iam_role.ecs_execution.arn
  task_role_arn            = aws_iam_role.ecs_task.arn

  container_definitions = jsonencode([{
    name  = "eval-worker"
    image = "${aws_ecr_repository.eval.repository_url}:latest"
    environment = [
      { name = "BEDROCK_REGION", value = "ap-northeast-1" },
      { name = "S3_BUCKET", value = aws_s3_bucket.eval_data.bucket }
    ]
    logConfiguration = {
      logDriver = "awslogs"
      options = {
        "awslogs-group"  = "/ecs/eval-worker"
        "awslogs-region" = "ap-northeast-1"
      }
    }
  }])
}

# --- AWS Budgets ---
resource "aws_budgets_budget" "eval_monthly" {
  name         = "eval-monthly-budget"
  budget_type  = "COST"
  limit_amount = "3000"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator        = "GREATER_THAN"
    threshold                  = 80
    threshold_type             = "PERCENTAGE"
    notification_type          = "ACTUAL"
    subscriber_email_addresses = ["ops@example.com"]
  }
}
```

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:
```sql
-- 評価実行あたりのBedrock呼び出し回数とコスト推定
fields @timestamp, eval_run_id, model_name, bedrock_calls, total_tokens
| stats sum(bedrock_calls) as calls, sum(total_tokens) as tokens by eval_run_id
| sort tokens desc

-- フィルタリング精度の推移
fields @timestamp, iteration, alignment_score, relevance_score
| filter task = "judge_alignment"
| sort @timestamp asc
```

**CloudWatch アラーム（Python）**:
```python
import boto3

cloudwatch = boto3.client("cloudwatch")

cloudwatch.put_metric_alarm(
    AlarmName="bedrock-eval-token-spike",
    ComparisonOperator="GreaterThanThreshold",
    EvaluationPeriods=1,
    MetricName="TokenUsage",
    Namespace="Custom/EvalPipeline",
    Period=3600,
    Statistic="Sum",
    Threshold=200000,
    ActionsEnabled=True,
    AlarmActions=["arn:aws:sns:ap-northeast-1:123456789:eval-alerts"],
    AlarmDescription="評価パイプラインのトークン使用量異常",
)
```

**評価結果のダッシュボード指標**:
```python
from aws_xray_sdk.core import xray_recorder, patch_all

patch_all()


@xray_recorder.capture("document_filter")
def filter_documents(docs: list[dict], judge_model: str) -> list[dict]:
    """LLMジャッジでドキュメントをフィルタリングする"""
    xray_recorder.put_annotation("doc_count", len(docs))
    xray_recorder.put_annotation("judge_model", judge_model)
    # ... フィルタリング処理 ...
    xray_recorder.put_metadata("pass_rate", len(passed) / len(docs))
    return passed
```

### コスト最適化チェックリスト

**アーキテクチャ選択**:
- [ ] 月1回評価 → Lambda + Bedrock（Serverless）$30-80/月
- [ ] 週1回評価 → Step Functions + Lambda（Hybrid）$200-500/月
- [ ] 日次評価 → ECS Fargate + Bedrock Batch（Container）$1,000-3,000/月

**リソース最適化**:
- [ ] Lambda: メモリ1024MBで最適化（Powertuning推奨）
- [ ] Bedrock Batch API: 非リアルタイム評価で50%割引活用
- [ ] S3 Intelligent-Tiering: 古い評価セットの自動階層化
- [ ] ECS Fargate Spot: 評価ワーカーにSpot活用（最大70%削減）
- [ ] 評価セットキャッシュ: コーパス未変更時は再生成スキップ

**LLMコスト削減**:
- [ ] ジャッジモデル: Claude 3.5 Haiku使用（Sonnetの1/10コスト）
- [ ] Prompt Caching: システムプロンプト固定で30-90%削減
- [ ] バッチ処理: ドキュメントを20件ずつまとめてジャッジ
- [ ] 生成済みクエリのJSON保存・再利用（コーパス未変更時）

**監視・アラート**:
- [ ] AWS Budgets: 月額予算設定（80%警告、100%アラート）
- [ ] CloudWatch: トークン使用量スパイク検知
- [ ] Cost Anomaly Detection: 自動異常検知
- [ ] 評価実行ごとのコストログ記録

**リソース管理**:
- [ ] 評価結果のTTL設定（DynamoDB、90日で自動削除）
- [ ] S3ライフサイクル: 古いコーパスバージョン30日で削除
- [ ] タグ戦略: eval-run-id、model-name でコスト可視化
- [ ] 開発環境: サンプルデータ（100件）で検証してからフル実行

## パフォーマンス最適化（Performance）

### 人手ラベルの効率的な収集

Chromaチームは、人手ラベルの収集について以下の知見を報告しています。

- **ドキュメントフィルタリング**: 約250件のドキュメントを手動ラベル付けし、LLMジャッジを5回イテレーションで校正。初期一致度46%から75.2%に改善
- **クエリラベル**: HDBSCANでクエリをクラスタリング後、各クラスタからMMR（Maximal Marginal Relevance）で上位5件を選択し、693件を手動ラベル付け
- **重み付け**: クラスタサイズに比例した重み付けにより、頻出クエリパターンを重視。ノイズポイントは重み0.1

Kelly Hong氏は講演で「人間の関与は非常に重要（Human involvement is very critical）」と述べ、約300件の人手ラベルが最低限必要であると推奨しています。

### ナイーブ生成 vs コンテキスト付き生成

| 指標 | ナイーブ生成 | コンテキスト付き生成 |
|------|------------|-------------------|
| クエリ-ドキュメントKLダイバージェンス | 0.207 | 0.159 |
| モデルランキング保存 | 保存 | 保存 |
| 絶対スコア | Ground-truthより大幅に高い | Ground-truthに近い |
| クエリスタイル | 整った質問文 | 本番に近い不完全なクエリ |

コンテキスト付き生成は、**アプリケーション説明と5-7件の実クエリ例**を含めることで、本番のクエリ分布により近い評価セットを生成すると報告されています。

## 運用での学び（Production Lessons）

### WandBotでの実例

Weights & Biasesでの適用結果から、以下の実務的な知見が得られたとChromaチームは述べています。

1. **使用中のモデルが最適でなかった**: WandBotで使用していたtext-embedding-3-smallは、自社データ評価では他モデルより低い性能を示した
2. **MTEBランキングの転移失敗**: jina-embeddings-v3はMTEB全英語タスクでtext-embedding-3-largeを上回るが、WandBotデータではtext-embedding-3-largeの方が高性能
3. **コーパス品質の問題発見**: フィルタリング過程で、ビデオ書き起こしやスタートアップ資金調達ニュースなど、検索対象として不適切なドキュメントが特定された

### LLMジャッジの限界

レポートで報告されているLLMジャッジの限界:

- **一致度の壁**: 5回のイテレーション後でも全体一致度は75.2%にとどまり、基準別ではIntent（意図適合）が56.8%と低い
- **「関連性」の定義の困難さ**: 何がユーザーにとって関連するかの定義は主観的であり、LLMと人間で判断が分かれる
- **一般化の制約**: WandBot以外のドメインでの検証は行われていない

### レポートが認めるその他の制約

- 本番クエリのうち**関連ドキュメントが存在しないケース**（133件の真の陰性）は評価対象外。リトリーバーがこれらに対して適切に「該当なし」を返せるかは測定していない
- 公開データセットでは重複排除のみ適用し、ドキュメントフィルタリングは行っていない

## 学術研究との関連（Academic Connection）

### 関連する学術研究

Chromaの手法は、以下の学術研究の流れに位置づけられます。

- **InPars / Promptagator**: LLMによる合成クエリ生成をリトリーバーの**訓練**に使用。Generative Benchmarkingは**評価**に特化している点が異なる
- **EvalGEN（Kim et al., 2024）**: LLMジャッジの評価基準を人間のラベルで校正する手法。Chromaのドキュメントフィルタリングはこの手法を採用
- **MTEB（Muennighoff et al., 2022）**: 56タスクの公開ベンチマーク。Chromaは公開ベンチマークの限界を示しつつ、Phase 1でMTEBデータセット上の一貫性を検証に使用
- **RTEB（NeurIPS 2026）**: 非公開データを含む過学習耐性ベンチマーク。MTEBとの順位相関ρ=0.38という発見は、Chromaの問題提起と整合する

### Chromaの手法の位置づけ

RTEBが**ベンチマーク側**でデータ汚染に対処するアプローチであるのに対し、Chromaの手法は**ユーザー側**で自社に最適化された評価セットを構築するアプローチです。両者は相補的であり、RTEB（またはMTEB）で候補を絞り込んだ後にGenerative Benchmarkingで最終選定する3段階評価プロセスが推奨されます。

## まとめと実践への示唆

Chromaチームが提案するGenerative Benchmarkingは、自社データから代表性のある評価セットを構築し、公開ベンチマークでは検出できないモデル間の性能差を発見するための実践的な手法です。

**主要な知見**:
- ナイーブなクエリ生成はLLMの記憶に依存し、公開ベンチマークのクエリをほぼ再現する
- コンテキスト（アプリ説明 + 実クエリ例5-7件）を与えることで、本番に近い分布のクエリが生成される
- WandBotでの検証により、MTEBランキングが特定ユースケースに転移しないケースが確認された
- LLMジャッジの校正には約300件の人手ラベルが必要で、5回程度のイテレーションで75.2%の一致度に達する

**実務への適用ステップ**:
1. 自社コーパスから約300件のドキュメントを手動ラベル付けする
2. LLMジャッジを校正し、コーパス全体をフィルタリングする
3. アプリケーション説明と実クエリ例を含めてクエリを生成する
4. 候補モデル3-5種を評価セットで比較し、統計的検定で有意差を確認する

## 参考文献

- **Blog URL**: [https://research.trychroma.com/generative-benchmarking](https://research.trychroma.com/generative-benchmarking)
- **GitHub**: [https://github.com/chroma-core/generative-benchmarking](https://github.com/chroma-core/generative-benchmarking)
- **Kelly Hong 講演録**: [Stop Trusting MTEB Rankings (Jason Liu Blog)](https://jxnl.co/writing/2025/09/11/stop-trusting-mteb-rankings-kelly-hong-chroma/)
- **Related Zenn article**: [https://zenn.dev/0h_n0/articles/0e30287e5aa2ab](https://zenn.dev/0h_n0/articles/0e30287e5aa2ab)
