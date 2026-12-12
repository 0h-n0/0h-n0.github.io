---
layout: post
title: "AWS公式ブログ解説: AgentCore長期メモリの内部アーキテクチャと実装パターン"
description: "Amazon Bedrock AgentCore Memoryの短期・長期メモリ2層構造と非同期ファクト抽出の仕組みを公式ブログに基づき解説"
categories: [blog, tech_blog]
tags: [AWS, Bedrock, AgentCore, memory, AI-agent, session-management]
date: 2026-12-13 09:30:00 +0900
source_type: tech_blog
source_domain: aws.amazon.com
source_url: https://aws.amazon.com/blogs/machine-learning/building-smarter-ai-agents-agentcore-long-term-memory-deep-dive/
zenn_article: cea63d16b0cef0
zenn_url: https://zenn.dev/0h_n0/articles/cea63d16b0cef0
math: true
mermaid: true
target_audience: "修士学生レベル"
---

本記事は [Building smarter AI agents: AgentCore long-term memory deep dive（AWS Machine Learning Blog）](https://aws.amazon.com/blogs/machine-learning/building-smarter-ai-agents-agentcore-long-term-memory-deep-dive/) および [AgentCore Memory公式ドキュメント](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory.html) の解説記事です。

## ブログ概要（Summary）

AWS公式ブログ「Building smarter AI agents: AgentCore long-term memory deep dive」は、Amazon Bedrock AgentCore Memoryの長期メモリ機能を詳細に解説している。AgentCore Memoryは短期メモリ（セッション内のイベント単位の対話履歴）と長期メモリ（セッションをまたいで抽出されたファクト・嗜好・要約）の2層構造で設計されており、開発者がベクトルストア・抽出パイプライン・ストレージを自前で構築する必要をなくすマネージドサービスである。公式ドキュメントによると、長期メモリの抽出は`CreateEvent`後に非同期で実行され、Summary・Semantic Fact・User Preferenceの3つの組み込み戦略（Strategy）が提供されている。

この記事は [Zenn記事: AgentCore Runtime V2のセッション設計とコールドスタート段階的削減の実装パターン](https://zenn.dev/0h_n0/articles/cea63d16b0cef0) の深掘りです。Zenn記事ではLayer 3（Memory API + S3）として対話コンテキストの永続化が紹介されており、本記事ではそのMemory APIの内部構造と実装パターンを掘り下げます。

## 情報源

- **種別**: 企業テックブログ（AWS Machine Learning Blog）
- **URL**: [https://aws.amazon.com/blogs/machine-learning/building-smarter-ai-agents-agentcore-long-term-memory-deep-dive/](https://aws.amazon.com/blogs/machine-learning/building-smarter-ai-agents-agentcore-long-term-memory-deep-dive/)
- **組織**: Amazon Web Services
- **関連ドキュメント**: [AgentCore Memory公式ドキュメント](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory.html)、[カスタマーサポートシナリオ](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-customer-scenario.html)

## 技術的背景（Technical Background）

AIエージェントが実用的な対話システムとして機能するためには、セッション内の文脈保持だけでなく、セッションをまたいだ情報の永続化が不可欠である。公式ドキュメントでは、シアトルへの旅行を計画するユーザーが「明日の天気は？」と聞いたときに「シアトル」という文脈を保持する短期メモリと、「窓側の席が好き」という嗜好を別のセッションで再利用する長期メモリの両方が必要だと説明されている。

従来、2層メモリの実装にはログ保存・ベクトルストア・抽出パイプライン・アクセス制御の各基盤が必要だった。AgentCore Memoryはこれらを統合し、`create_event`と`retrieve_memory_records`の2つのAPIで利用可能にしている。Zenn記事のLayer 3に相当し、Session Storage（Layer 2、ランタイム更新でリセット）と異なり明示削除まで永続する。

## 実装アーキテクチャ（Architecture）

### 2層メモリ構造

AgentCore Memoryのアーキテクチャは、短期メモリと長期メモリの2層で構成される。

```mermaid
graph TD
    A[ユーザー対話] -->|create_event| B[短期メモリ]
    B -->|非同期抽出| C[長期メモリ]
    B -->|list_events| D[セッション復元]
    C -->|retrieve_memory_records| E[クロスセッション活用]
    
    B ---|イベント単位の生データ<br/>保持: 3-365日| B
    C ---|抽出済みレコード<br/>保持: 31日以上 or 無期限| C
```

**短期メモリ**はセッション内の対話をイベント単位で保存する。各イベントは`memoryId`・`actorId`・`sessionId`の3つのキーで識別され、ユーザーの質問、エージェントの応答、ツール実行結果などがペイロードとして記録される。セッション再開時には`list_events`で直近の対話を復元する。

**長期メモリ**は短期メモリのイベントから非同期で構造化レコードを抽出する。公式ドキュメントによると、抽出プロセスは`CreateEvent`呼び出し後または`IngestData`でのコンテンツ投入後にバックグラウンドで実行され、(1) 生の対話からの情報抽出、(2) 既存レコードとの統合（Consolidation）の2段階で処理される。

### APIサーフェス

AgentCore Memoryは2つのAPIクライアントを使い分ける。

| API種別 | boto3クライアント | 主要操作 |
|---------|-----------------|---------|
| コントロールプレーン | `bedrock-agentcore-control` | `create_memory`, `get_memory`, `update_memory` |
| データプレーン | `bedrock-agentcore` | `create_event`, `list_events`, `retrieve_memory_records` |

コントロールプレーンはメモリリソースのライフサイクル管理（作成・設定変更・削除）を担当し、データプレーンは実際のイベント書き込みとレコード検索を担当する。

### メモリ戦略（Memory Strategy）

公式ドキュメントでは、長期メモリの抽出ロジックを「戦略（Strategy）」として定義する。2026年12月時点で以下の4種類の組み込み戦略が確認されている。

| 戦略名 | SDK キー | CLI名 | 用途 |
|--------|---------|-------|------|
| Session Summary | `summaryMemoryStrategy` | `SUMMARIZATION` | セッション単位の要約 |
| User Preference | `userPreferenceMemoryStrategy` | `USER_PREFERENCE` | ユーザーの安定した嗜好 |
| Semantic Fact | （未確認） | `SEMANTIC` | 事実・知識の抽出 |
| Episodic | （未確認） | `EPISODIC` | タスク結果からの学習 |

各戦略は`namespaceTemplates`でレコードの格納先パスを指定する。例えば、Summary戦略では`/summaries/{actorId}/{sessionId}/`、Preference戦略では`/users/{actorId}/preferences/`のようにテンプレート変数を使って構造化する。

### 名前空間（Namespace）設計

名前空間はパス形式の文字列で、テンプレート変数（`{actorId}`、`{sessionId}`等）により動的に展開される。公式ドキュメントのカスタマーサポートシナリオでは以下の設計パターンが示されている。

- **完全一致検索**: `namespace="/users/user-sarah-123/preferences"` — 特定ユーザーの嗜好レコードを取得
- **プレフィックス検索**: `namespacePath="/summaries/user-sarah-123/"` — 特定ユーザーの全セッション要約を横断取得

この設計により、`{actorId}`を含めることで顧客間のデータ分離が自然に実現される。IAMポリシーと組み合わせて、サービスロールがアクセスできるメモリリソースを制限することも可能である。

## 実装パターン（Implementation Patterns）

### メモリリソースの作成

Summary戦略とUser Preference戦略を持つメモリリソースの作成例を示す。

```python
import boto3
import time

control_client = boto3.client("bedrock-agentcore-control")
data_client = boto3.client("bedrock-agentcore")

response = control_client.create_memory(
    name="HelpdeskAgentMemory",
    description="Memory for IT helpdesk agent with session summaries and user preferences.",
    eventExpiryDuration=30,
    memoryStrategies=[
        {
            "summaryMemoryStrategy": {
                "name": "SessionSummarizer",
                "namespaceTemplates": ["/summaries/{actorId}/{sessionId}/"],
            }
        },
        {
            "userPreferenceMemoryStrategy": {
                "name": "UserPreferenceExtractor",
                "namespaceTemplates": ["/users/{actorId}/preferences/"],
            }
        },
    ],
)
memory_id = response["memory"]["id"]

while True:
    status = control_client.get_memory(memoryId=memory_id)
    mem_status = status.get("memory", {}).get("status")
    if mem_status == "ACTIVE":
        break
    elif mem_status == "FAILED":
        raise RuntimeError("Memory resource creation FAILED.")
    time.sleep(10)
```

`eventExpiryDuration`は3〜365日（デフォルト30日）。変更は新規イベントにのみ適用される。

### 対話イベントの書き込みと復元

Zenn記事の`save_conversation_event`関数に対応するパターンとして、公式ドキュメントでは以下のように対話をイベントとして保存する。

```python
from datetime import datetime, timezone

data_client.create_event(
    memoryId=memory_id,
    actorId="user-tanaka-456",
    sessionId="helpdesk-session-001",
    eventTimestamp=datetime.now(timezone.utc),
    payload=[
        {
            "conversational": {
                "role": "USER",
                "content": {"text": "VPN接続が頻繁に切れます。Windows 11を使っています。"},
            }
        },
        {
            "conversational": {
                "role": "ASSISTANT",
                "content": {
                    "text": "VPN切断の問題を調査します。まず、VPNクライアントのバージョンを確認してください。"
                },
            }
        },
    ],
)
```

セッション再開時の対話復元は`list_events`で行う。公式ドキュメントのサンプルでは`reversed()`で時系列順に並べ替えている。

```python
response = data_client.list_events(
    memoryId=memory_id,
    actorId="user-tanaka-456",
    sessionId="helpdesk-session-001",
    maxResults=10,
)
for event in reversed(response.get("events", [])):
    for item in event.get("payload", []):
        conv = item.get("conversational", {})
        if conv:
            print(f"{conv['role']}: {conv['content']['text']}")
```

### 長期メモリの検索

`create_event`後に非同期で抽出された長期メモリレコードは、`retrieve_memory_records`でセマンティック検索できる。

```python
prefs = data_client.retrieve_memory_records(
    memoryId=memory_id,
    namespace="/users/user-tanaka-456/preferences",
    searchCriteria={"searchQuery": "ユーザーの使用環境やOS設定の好みは？"},
)
for record in prefs.get("memoryRecordSummaries", []):
    print(record)

summaries = data_client.retrieve_memory_records(
    memoryId=memory_id,
    namespacePath="/summaries/user-tanaka-456/",
    searchCriteria={"searchQuery": "過去にどのような技術的問題を報告したか？"},
)
```

**注意**: 長期メモリ抽出は非同期のため、`create_event`直後にはレコードが利用できない。公式サンプルでは60秒の待機後に検索している。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

AgentCore Memoryを組み込んだエージェントシステムの構成を、トラフィック規模別に示す。

**トラフィック量別の推奨構成**:

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト概算 | 主要サービス |
|------|--------------|---------|-------------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $80-200 | Lambda + AgentCore Memory + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $400-1,000 | Lambda + ECS Fargate + AgentCore Memory + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $2,500-6,000 | EKS + AgentCore Memory + ElastiCache + S3 |

**Small構成の詳細**（月額$80-200）:
- **Lambda**: 1GB RAM, 60秒タイムアウト ($25/月)
- **AgentCore Memory**: イベント書き込み + 長期メモリ検索 ($30-80/月、利用量依存)
- **Bedrock**: Claude 3.5 Haiku, Prompt Caching有効 ($80/月)
- **DynamoDB**: セッションメタデータ On-Demand ($10/月)
- **CloudWatch**: 基本監視 ($5/月)

**Medium構成の詳細**（月額$400-1,000）:
- ECS Fargate 0.5 vCPU×2 ($120) + AgentCore Memory ($100-250) + Bedrock Sonnet Batch ($400) + ElastiCache ($15)

**Large構成の詳細**（月額$2,500-6,000）:
- EKS ($72) + EC2 Spot g5.xlarge×2-4 ($800) + AgentCore Memory ($500-1,500) + Bedrock Batch ($2,000) + ElastiCache ($50)

**コスト削減テクニック**: `eventExpiryDuration`最小化、`recordExpiryDurationDays`でTTL設定（最小31日）、Bedrock Batch API（50%割引）、Prompt Caching（30-90%削減）。

**注意**: 上記は2026年12月時点のAWS東京リージョン概算値。AgentCore Memory料金は利用量依存のため、[AWS料金計算ツール](https://calculator.aws/)で確認を推奨。

### Terraformインフラコード

**Small構成（Serverless）: Lambda + AgentCore Memory + DynamoDB**

```hcl
resource "aws_iam_role_policy" "agentcore_memory" {
  role = aws_iam_role.lambda_agentcore.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = [
        "bedrock-agentcore:CreateEvent",
        "bedrock-agentcore:ListEvents",
        "bedrock-agentcore:RetrieveMemoryRecords"
      ]
      Resource = "arn:aws:bedrock-agentcore:ap-northeast-1:*:memory/*"
    }]
  })
}

resource "aws_lambda_function" "agent_handler" {
  function_name = "helpdesk-agent-memory"
  role          = aws_iam_role.lambda_agentcore.arn
  runtime       = "python3.12"
  timeout       = 60
  memory_size   = 1024
  environment {
    variables = {
      AGENTCORE_MEMORY_ID = var.memory_id
      BEDROCK_MODEL_ID    = "anthropic.claude-3-5-haiku-20241022-v1:0"
    }
  }
}

resource "aws_dynamodb_table" "session_metadata" {
  name         = "agent-session-metadata"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "session_id"
  attribute { name = "session_id"; type = "S" }
  ttl { attribute_name = "expire_at"; enabled = true }
}
```

**Large構成（Container）: EKS + ElastiCache**

```hcl
module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.0"
  cluster_name    = "agent-memory-cluster"
  cluster_version = "1.31"
  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets
}

resource "aws_elasticache_replication_group" "memory_cache" {
  replication_group_id       = "agent-memory-cache"
  description                = "Cache for AgentCore Memory records"
  node_type                  = "cache.t3.micro"
  num_cache_clusters         = 2
  engine                     = "redis"
  engine_version             = "7.1"
  at_rest_encryption_enabled = true
  transit_encryption_enabled = true
}

resource "aws_budgets_budget" "agent_monthly" {
  name         = "agent-memory-monthly-budget"
  budget_type  = "COST"
  limit_amount = "6000"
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

### セキュリティベストプラクティス

公式ドキュメントのベストプラクティスでは以下が推奨されている。

1. **メモリポイズニング対策**: `CreateEvent`前にガードレールでユーザー入力をサニタイズ
2. **最小権限IAM**: AWS管理ポリシーから開始し、カスタム管理ポリシーへ絞り込む
3. **暗号化**: デフォルトはAWS所有キー。`encryptionKeyArn`で顧客管理KMSキーを指定可能。ただしイベントメタデータは顧客管理キーで暗号化されない

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:

```sql
-- AgentCore Memory API呼び出し頻度の監視
fields @timestamp, eventName, memoryId
| filter eventSource = "bedrock-agentcore.amazonaws.com"
| stats count(*) as api_calls by eventName, bin(1h)
| sort api_calls desc
```

**CloudWatch アラーム（コスト重視）**:

```python
import boto3

cloudwatch = boto3.client("cloudwatch")
cloudwatch.put_metric_alarm(
    AlarmName="agentcore-memory-api-spike",
    ComparisonOperator="GreaterThanThreshold",
    EvaluationPeriods=1,
    MetricName="CallCount",
    Namespace="AWS/Usage",
    Period=3600,
    Statistic="Sum",
    Threshold=10000,
    AlarmActions=["arn:aws:sns:ap-northeast-1:123456789:cost-alerts"],
    AlarmDescription="AgentCore Memory API呼び出し数異常",
)
```

### コスト最適化チェックリスト

- [ ] アーキテクチャ選択: ~100 req/日→Serverless、~1,000→Hybrid、10,000+→Container
- [ ] `eventExpiryDuration`を最小化（3-365日）、`recordExpiryDurationDays`でTTL設定（最小31日）
- [ ] 不要な戦略の無効化、`maxResults`でイベント取得量を制限
- [ ] Bedrock Batch API（50%割引）、Prompt Caching（30-90%削減）を活用
- [ ] AWS Budgets（80%警告）、CloudWatch API呼び出し数監視、Cost Anomaly Detection有効化
- [ ] 未使用メモリリソースの削除、タグ戦略（環境別）でコスト可視化

## パフォーマンス最適化（Performance）

公式ドキュメントからは具体的なレイテンシ数値は公開されていないが、以下の特性が読み取れる。

- **短期メモリ（`list_events`）**: `maxResults`でページサイズを制御し、不要なデータ転送を削減可能
- **長期メモリ（`retrieve_memory_records`）**: セマンティック検索を伴うため、短期メモリより高レイテンシの可能性がある
- **非同期抽出**: カスタマーサポートシナリオでは60秒の待機後に長期メモリを検索しているが、保証されるレイテンシではない

**チューニング**: エージェント起動時に`retrieve_memory_records`を事前呼び出ししてキャッシュする、`list_events`の`maxResults`を必要最小限にする等が有効である。

## 運用での学び（Production Lessons）

公式ドキュメントから導出される運用上の教訓を整理する。

- **イベント保持期間の罠**: `eventExpiryDuration`変更は新規イベントにのみ適用される。期限切れイベントは復元不可。保持期間は慎重に設定すべきである
- **名前空間設計**: テンプレートは作成時に定義され、後から変更するにはリソース再作成が必要になる可能性がある。`{actorId}`をトップレベルに置きテナント分離を確保する
- **メモリポイズニング**: 長期メモリは対話から自動抽出されるため、偽情報注入リスクがある。ガードレールによるサニタイズが不可欠
- **暗号化キー**: コンプライアンス要件がある場合は`encryptionKeyArn`で顧客管理KMSキーを指定する

## 学術研究との関連（Academic Connection）

AgentCore Memoryの2層構造は、認知科学の作業記憶（Working Memory）と長期記憶（Long-Term Memory）モデルに対応する。MongoDB の「State Persistence: The Problem of Agent Reliability」では、状態（単一実行の生成物）とメモリ（実行間の持ち越し）を区別しており、AgentCore Memoryの短期・長期メモリはこの分類と整合する。AWS Well-Architected Agentic AI Lensでも、メモリをセッションスコープと永続名前空間に分類し、障害時のグレースフルデグラデーションを設計することが推奨されている。

## まとめと実践への示唆

AgentCore Memoryは`create_event`と`retrieve_memory_records`を中心に、2層メモリをマネージドサービスとして提供する。Zenn記事の3層永続化アーキテクチャにおいてLayer 3を担い、ランタイム更新やmicroVM終了でも消失しない。導入時は名前空間設計の事前検討、イベント保持期間のコスト影響把握、メモリポイズニング対策のガードレール組み込みが重要である。

## 参考文献

- **Blog URL**: [Building smarter AI agents: AgentCore long-term memory deep dive - AWS Machine Learning Blog](https://aws.amazon.com/blogs/machine-learning/building-smarter-ai-agents-agentcore-long-term-memory-deep-dive/)
- **公式ドキュメント**: [Add memory to your Amazon Bedrock AgentCore agent](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory.html)
- **カスタマーサポートシナリオ**: [Scenario: A customer support AI agent using AgentCore Memory](https://docs.aws.amazon.com/bedrock-agentcore/latest/devguide/memory-customer-scenario.html)
- **エピソディックメモリ**: [Build agents to learn from experiences using Amazon Bedrock AgentCore episodic memory - AWS Machine Learning Blog](https://aws.amazon.com/cn/blogs/machine-learning/build-agents-to-learn-from-experiences-using-amazon-bedrock-agentcore-episodic-memory/)
- **Agentic AI Lens**: [AWS Well-Architected Agentic AI Lens](https://docs.aws.amazon.com/wellarchitected/latest/agentic-ai-lens/agentrel03.html)
- **Related Zenn article**: [AgentCore Runtime V2のセッション設計とコールドスタート段階的削減の実装パターン](https://zenn.dev/0h_n0/articles/cea63d16b0cef0)
