---
layout: post
title: "ICML 2025論文解説: Auditing Prompt Caching in Language Model APIs"
description: "17社のLLM APIプロバイダーにおけるプロンプトキャッシュの実態を統計的に監査し、7社でグローバルキャッシュ共有によるプライバシーリスクを発見した研究の解説"
categories: [blog, paper, conference]
tags: [prompt-caching, LLM, security, privacy, API, side-channel]
date: 2026-12-08 09:00:00 +0900
source_type: conference
conference: ICML 2025
source_url: https://arxiv.org/abs/2502.07776
zenn_article: bebbeff3b550bb
zenn_url: https://zenn.dev/0h_n0/articles/bebbeff3b550bb
math: true
mermaid: true
target_audience: "修士学生レベル"
---

本記事は [https://arxiv.org/abs/2502.07776](https://arxiv.org/abs/2502.07776) の解説記事です。

## 論文概要（Abstract）

プロンプトキャッシュはLLM APIの推論コストとレイテンシを削減する仕組みだが、キャッシュされたプロンプトとそうでないプロンプトの応答時間差がデータ依存のタイミング変動を生み出す。Stanford大学の研究チームは、この性質を利用してLLM APIプロバイダーにおけるキャッシュの存在と共有範囲を検出する統計的監査手法を構築した。著者らは17社のAPIプロバイダーを監査し、8社でプロンプトキャッシュを検出、うち7社でグローバルキャッシュ共有（異なる組織間でのキャッシュ共有）を発見したと報告している。

この記事は [Zenn記事: Claude・OpenAI・GeminiのプロンプトキャッシュでLLM APIコストを最大95%削減する実装手法](https://zenn.dev/0h_n0/articles/bebbeff3b550bb) の深掘りです。

## 情報源

- **会議名**: ICML 2025（International Conference on Machine Learning）
- **年**: 2025
- **URL**: [https://arxiv.org/abs/2502.07776](https://arxiv.org/abs/2502.07776)
- **著者**: Chenchen Gu, Xiang Lisa Li, Rohith Kuditipudi, Percy Liang, Tatsunori Hashimoto（Stanford University）
- **掲載**: PMLR volume 267, pages 20477–20496
- **コード**: [github.com/chenchenygu/auditing-prompt-caching](https://github.com/chenchenygu/auditing-prompt-caching)

## カンファレンス情報

**ICMLについて**: ICML（International Conference on Machine Learning）は機械学習分野の最高峰国際会議の一つであり、NeurIPSと並んで最も権威ある学会として知られる。本論文はICML 2025に採択され、LLM APIのセキュリティとプライバシーに関する重要な知見を提供している。

## 背景と動機（Background & Motivation）

プロンプトキャッシュは、同じプレフィックスを持つリクエストのKVテンソルを再利用することで推論コストを削減する技術である。Anthropic、OpenAI、Googleをはじめとする主要プロバイダーが提供しており、キャッシュ読取の入力トークンコストを最大95%削減できるとされている。

しかし著者らは、このキャッシュ機構が**タイミングサイドチャネル**を生み出す点に着目した。キャッシュヒット時はプリフィル計算をスキップするためレスポンスが高速になり、この時間差を外部から観測できる。さらにキャッシュがユーザー間で共有されている場合、攻撃者は他ユーザーのプロンプトのプレフィックスを推測できる可能性がある。

著者らは、プロンプトキャッシュの共有レベル（ユーザー単位・組織単位・グローバル）を体系的に監査する手法が存在しなかったことを指摘し、統計的仮説検定に基づく監査フレームワークを構築した。

## 技術的詳細（Technical Details）

### 監査手法のアーキテクチャ

著者らが構築した監査フレームワークは、4段階のエスカレーション構造を持つ。

```mermaid
graph TB
    L1["Level 1: 同一プロンプト（Per-user）"]
    L2["Level 2: 同一プレフィックス（Per-user）"]
    L3["Level 3: 同一プレフィックス（Per-org）"]
    L4["Level 4: 同一プレフィックス（Global）"]
    L1 -->|検出| L2
    L2 -->|検出| L3
    L3 -->|検出| L4
    L1 -->|非検出| STOP1[監査終了]
    L2 -->|非検出| STOP2[監査終了]
    L3 -->|非検出| STOP3[監査終了]
```

各レベルで前のレベルでキャッシュが検出された場合のみ次のレベルに進む設計となっている。

### 統計的検定手法

著者らは**二標本Kolmogorov-Smirnov検定**（片側）を採用している。帰無仮説 $H_0$ は「APIにキャッシュが存在しない」であり、対立仮説 $H_1$ は「キャッシュが存在し、ヒット時のレスポンスがミス時より高速になる」である。

検定統計量は2つの経験分布関数の最大差分であり、以下のように定義される：

$$
D_n^+ = \sup_x \left[ F_{\text{hit}}(x) - F_{\text{miss}}(x) \right]
$$

ここで、
- $F_{\text{hit}}(x)$: キャッシュヒット手続きのレスポンス時間の経験分布関数
- $F_{\text{miss}}(x)$: キャッシュミス手続きのレスポンス時間の経験分布関数

著者らは有意水準を $\alpha = 10^{-8}$ と極めて厳しく設定し、さらにBonferroni補正を適用している。具体的には、NumVictimRequests（1, 5, 25の3パターン）で$\alpha$を3で割り、タイミング測定方法（クライアント側・サーバー側）が2つある場合はさらに2で割る。

### プロンプト設計

監査用プロンプトはランダム英字列で構成される。BPEトークナイザーがスペースで分割する性質を利用し、各文字をスペースで区切ることで正確に`PromptLength`トークンになるよう設計されている。著者らは、2つのランダムプロンプトが15トークンのプレフィックスを偶然共有する確率は $10^{-25}$ 未満であると述べている。

主要パラメータ設定は以下の通りである（論文Section 4.1より）：

| パラメータ | 値 | 説明 |
|-----------|-----|------|
| PromptLength | 5,000 | プロンプトのトークン数 |
| NumSamples | 250 | 測定サンプル数 |
| $\alpha$ | $10^{-8}$ | 有意水準（Bonferroni補正前） |
| PrefixFraction | 0.95（Level 2以降） | プレフィックスの共有割合 |

### キャッシュヒット/ミスの測定手順

**キャッシュミス手続き**: 毎回ランダムなプロンプトを送信する。同一プレフィックスを共有しないため、キャッシュヒットは発生しない。

**キャッシュヒット手続き**: 「被害者」ユーザーがプロンプト$x$を繰り返し送信してキャッシュを温め、その後「攻撃者」がプレフィックスを共有するプロンプト$\tilde{x}$を送信する。レスポンス時間は`max_tokens=1`として測定し、TTFT（Time To First Token）に近似する。

## 主要な監査結果

### 検出結果の全体像

著者らは2024年9月〜10月にカリフォルニアのクライアントから監査を実施した（論文Section 4.2, Table 1-2より）。

**キャッシュ検出あり（8社9モデル）**:

| プロバイダー | モデル | Per-org共有 | グローバル共有 | 平均精度 |
|-------------|--------|-----------|-------------|---------|
| Azure | text-embedding-3-small | — | ✓ | 0.80 |
| Deep Infra | Llama 3.1 8B | — | ✓ | 0.84 |
| Fireworks | Llama 3.1 8B | ✓ | ✓ | 0.77-0.79 |
| Lepton | Llama 3.1 8B | — | ✓ | 0.70-0.71 |
| OpenAI | text-embedding-3-small | ✓ | ✓ | 0.78-0.79 |
| Perplexity | Llama 3.1 8B | — | ✓ | 0.90 |
| Replicate | Llama 3 8B | — | ✓ | 1.00 |
| Anthropic | Claude 3 Haiku | ✓ | ✗ | 0.84 |
| OpenAI | GPT-4o mini | ✓ | ✗ | 0.79-0.86 |

**キャッシュ非検出（9社）**: Amazon（Bedrock経由のClaude 3 Haiku）、Cohere、DeepSeek、Google（Gemini）、Groq、Hyperbolic、Mistral、OctoAI、Together。

著者らは、AnthropicとOpenAI GPT-4o miniで組織単位の共有は検出されたがグローバル共有は検出されなかった点について、両社の公開ドキュメントと一致すると述べている。

### グローバルキャッシュ共有のp値

グローバル共有（Level 4）の代表的なp値は以下の通りである（論文Table 6より）：

- **Replicate**: $p = 8.6 \times 10^{-150}$（サーバー側、1リクエスト）
- **Perplexity**: $p = 5.3 \times 10^{-74}$（クライアント側、1リクエスト）
- **Deep Infra**: $p = 7.5 \times 10^{-38}$（クライアント側、5リクエスト）
- **Fireworks**: $p = 5.2 \times 10^{-32}$（サーバー側、5リクエスト）

これらの値は統計的に極めて強い証拠であり、偶然による結果である可能性は事実上ゼロである。

### アーキテクチャ漏洩の発見

著者らはプレフィックスキャッシュの性質を利用して、モデルアーキテクチャの推定も可能であることを示した（論文Section 5より）。

プレフィックスベースのKVキャッシュ再利用は、**decoder-only（因果的）Transformer**でのみ可能である。encoder-onlyモデルでは各トークンがプロンプト全体にアテンドするため、サフィックスを変えればキャッシュヒットは発生しない。

著者らはこの性質を利用し、OpenAIの`text-embedding-3-small`がdecoder-only Transformerであることを示す証拠を得たと報告している。これは従来公開されていなかった情報である。

さらに、キャッシュヒット時に返される埋め込みベクトルが通常時と座標あたり $10^{-4}$ 〜 $10^{-5}$ 程度異なることを発見した。著者らは、キャッシュされたKVが低精度で保存されている可能性を示唆している。

## セキュリティ・プライバシーの含意

### プライバシーリスク

**グローバル共有の脅威**: グローバルキャッシュ共有が存在するプロバイダーでは、攻撃者は異なる組織のユーザーが特定のプレフィックスを持つプロンプトを送信したかどうかを、タイミングの差異から推測できる可能性がある。著者らはこれを「最も高いリスク」と評価している。

**プロンプト抽出の実現可能性**: 著者らは幅優先のトークン単位抽出を試みたが、1トークンの追加キャッシュを信頼性をもって検出することはできなかったと報告している。また、攻撃者自身の送信がキャッシュを汚染するため、後続の測定が混乱する問題もある。ただし、既知のテンプレートに個人データスロットを含むケースでは抽出が容易になる可能性があると指摘している。

### 知的財産リスク

ユーザー単位のキャッシュであっても、プレフィックスベースのキャッシュ動作からモデルのアーキテクチャ（decoder-only vs encoder-only）を推定できるため、プロプライエタリな埋め込みモデルの設計情報が漏洩するリスクがある。

### 推奨される緩和策

著者らは以下の緩和策を提案している（論文Section 6より）：

1. **ユーザー単位のキャッシュに限定**: グローバル共有を廃止し、プライバシーリスクを排除する。異なるユーザーが長いプレフィックスを共有することは稀であるため、パフォーマンスへの影響は限定的と主張している。
2. **キャッシュポリシーの開示**: 共有レベルを文書化し、顧客がリスクを判断できるようにする。
3. **キャッシュの無効化**: タイミングサイドチャネルを完全に排除する最強の手段だが、パフォーマンス上の利点も失われる。
4. **人工的な遅延の追加**: キャッシュヒット時にミスと同等の遅延を加えることで、タイミング差を消す。ユーザーのレイテンシ改善は失われるが、プロバイダーのGPUコスト削減は維持される。

## 責任ある開示と業界対応

著者らは2024年10月に各プロバイダーに結果を開示し、60日間の猶予を設けたと報告している。その結果：

- **OpenAI**: `text-embedding-3-small`のグローバル共有は論文公開前にパッチされた
- **少なくとも5社**がキャッシュ共有のポリシーを変更（組織間共有の無効化やドキュメント更新など）

## 実装のポイント（Implementation）

本論文の知見をプロダクションシステムに活用する際の要点を整理する。

### キャッシュ監査の実装

著者らが公開しているコードは、約3,400万プロンプトトークンで1回のテストを実行でき、コストは$1.69〜$8.44程度である。自社システムで同様の監査を行う際は以下を考慮する：

1. **ランダムプロンプト生成**: BPEトークナイザーの性質を利用し、スペース区切りのランダム文字列で正確なトークン数を制御
2. **タイミング測定**: サーバー側のタイミング情報（HTTPヘッダー等）が利用可能であればクライアント側よりも精度が高い
3. **統計的検定**: KS検定に加え、十分なサンプルサイズ（250以上）と厳格な有意水準設定が必要

### キャッシュセキュリティの考慮事項

プロンプトキャッシュを本番導入する際は以下を確認すべきである：

- 利用プロバイダーのキャッシュ共有ポリシーの確認（グローバル共有 vs 組織単位 vs ユーザー単位）
- 機密性の高いプロンプトをキャッシュ対象に含めるリスクの評価
- キャッシュヒット率のモニタリングにおけるタイミング情報の取り扱い

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

本論文の知見を踏まえ、プロンプトキャッシュのセキュリティ監査と安全な運用を実現するAWS構成を提示する。

**トラフィック量別の推奨構成**:

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト | 主要サービス |
|------|--------------|---------|-----------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $50-150 | Lambda + Bedrock + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $300-800 | Lambda + ECS Fargate + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $2,000-5,000 | EKS + Karpenter + EC2 Spot |

**Small構成の詳細**（月額$50-150）:
- **Lambda**: 1GB RAM, 30秒タイムアウト ($20/月)
- **Bedrock**: Claude 3.5 Haiku, Prompt Caching有効 ($80/月)
- **DynamoDB**: On-Demand, キャッシュヒット率記録用 ($10/月)
- **CloudWatch**: タイミング異常検知 ($5/月)
- **API Gateway**: REST API ($5/月)

**Medium構成の詳細**（月額$300-800）:
- **Lambda**: イベント処理 ($50/月)
- **ECS Fargate**: 0.5 vCPU, 1GB RAM × 2タスク ($120/月)
- **Bedrock**: Claude 3.5 Sonnet, Batch API活用 ($400/月)
- **ElastiCache Redis**: cache.t3.micro, タイミングログ集約 ($15/月)
- **Application Load Balancer**: ($20/月)

**Large構成の詳細**（月額$2,000-5,000）:
- **EKS**: コントロールプレーン ($72/月)
- **EC2 Spot Instances**: g5.xlarge × 2-4台 (平均$800/月)
- **Karpenter**: 自動スケーリング（追加コストなし）
- **Bedrock Batch**: 50%割引活用 ($2,000/月)
- **S3**: プロンプトキャッシュストレージ ($20/月)
- **CloudWatch + X-Ray**: 詳細監視 ($100/月)

**コスト削減テクニック**:
- Spot Instances使用で最大90%削減（EKS + Karpenter）
- Reserved Instances購入で最大72%削減（1年コミット）
- Bedrock Batch API使用で50%削減
- Prompt Caching有効化で30-90%削減

**コスト試算の注意事項**: 上記は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値です。実際のコストはトラフィックパターン、リージョン、バースト使用量により変動します。最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認してください。

### Terraformインフラコード

**Small構成 (Serverless): Lambda + Bedrock + DynamoDB**

```hcl
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "cache-audit-vpc"
  cidr = "10.0.0.0/16"
  azs  = ["ap-northeast-1a", "ap-northeast-1c"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]

  enable_nat_gateway   = false
  enable_dns_hostnames = true
}

resource "aws_iam_role" "lambda_bedrock" {
  name = "cache-audit-lambda-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "bedrock_invoke" {
  role = aws_iam_role.lambda_bedrock.id
  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
      Resource = "arn:aws:bedrock:ap-northeast-1::foundation-model/anthropic.claude-3-5-haiku*"
    }]
  })
}

resource "aws_lambda_function" "cache_audit" {
  filename      = "lambda.zip"
  function_name = "cache-audit-handler"
  role          = aws_iam_role.lambda_bedrock.arn
  handler       = "index.handler"
  runtime       = "python3.12"
  timeout       = 60
  memory_size   = 1024

  environment {
    variables = {
      BEDROCK_MODEL_ID    = "anthropic.claude-3-5-haiku-20241022-v1:0"
      DYNAMODB_TABLE      = aws_dynamodb_table.timing_log.name
      ENABLE_PROMPT_CACHE = "true"
    }
  }
}

resource "aws_dynamodb_table" "timing_log" {
  name         = "cache-timing-log"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "request_id"

  attribute {
    name = "request_id"
    type = "S"
  }

  ttl {
    attribute_name = "expire_at"
    enabled        = true
  }
}

resource "aws_cloudwatch_metric_alarm" "timing_anomaly" {
  alarm_name          = "cache-timing-anomaly"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "Duration"
  namespace           = "AWS/Lambda"
  period              = 3600
  statistic           = "Sum"
  threshold           = 100000
  alarm_description   = "キャッシュタイミング異常検知"

  dimensions = {
    FunctionName = aws_lambda_function.cache_audit.function_name
  }
}
```

**Large構成 (Container): EKS + Karpenter + Spot Instances**

```hcl
module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.0"

  cluster_name    = "cache-audit-cluster"
  cluster_version = "1.31"

  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets

  cluster_endpoint_public_access = true
  enable_cluster_creator_admin_permissions = true
}

resource "kubectl_manifest" "karpenter_provisioner" {
  yaml_body = <<-YAML
    apiVersion: karpenter.sh/v1alpha5
    kind: Provisioner
    metadata:
      name: spot-provisioner
    spec:
      requirements:
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["spot"]
        - key: node.kubernetes.io/instance-type
          operator: In
          values: ["g5.xlarge", "g5.2xlarge"]
      limits:
        resources:
          cpu: "32"
          memory: "128Gi"
      providerRef:
        name: default
      ttlSecondsAfterEmpty: 30
  YAML
}

resource "aws_budgets_budget" "monthly" {
  name         = "cache-audit-monthly"
  budget_type  = "COST"
  limit_amount = "5000"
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

**本番環境での推奨設定**:

1. **ネットワークセキュリティ**: EKSは`cluster_endpoint_public_access = false`に設定し、VPN/Direct Connect経由でアクセス。Lambda はVPC内配置。
2. **認証・認可**: IAMロール最小権限、MFA必須、IRSA（IAM Roles for Service Accounts）使用。
3. **シークレット管理**: AWS Secrets Manager使用。環境変数へのハードコード禁止。シークレットローテーション90日ごと。
4. **監査**: CloudTrail全リージョン有効化。Config有効化。GuardDuty有効化。
5. **データ保護**: TLS 1.2以上必須。S3/DynamoDB/EBS全てKMS暗号化。

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:

```sql
-- キャッシュヒット率異常検知
fields @timestamp, request_id, cache_hit, response_time_ms
| stats avg(response_time_ms) as avg_latency,
        sum(cache_hit) / count(*) as hit_rate by bin(1h)
| filter hit_rate < 0.5

-- タイミングサイドチャネル検知: ヒット/ミスの時間差
fields @timestamp, cache_hit, response_time_ms
| stats pct(response_time_ms, 50) as p50 by cache_hit, bin(5m)
```

**CloudWatch アラーム（キャッシュ異常検知）**:

```python
import boto3

cloudwatch = boto3.client('cloudwatch')

cloudwatch.put_metric_alarm(
    AlarmName='cache-hit-rate-drop',
    ComparisonOperator='LessThanThreshold',
    EvaluationPeriods=2,
    MetricName='CacheHitRate',
    Namespace='Custom/LLMCache',
    Period=300,
    Statistic='Average',
    Threshold=0.3,
    ActionsEnabled=True,
    AlarmActions=['arn:aws:sns:ap-northeast-1:123456789:cache-alerts'],
    AlarmDescription='キャッシュヒット率低下（プレフィックス変更の可能性）'
)

cloudwatch.put_metric_alarm(
    AlarmName='timing-variance-spike',
    ComparisonOperator='GreaterThanThreshold',
    EvaluationPeriods=1,
    MetricName='ResponseTimeVariance',
    Namespace='Custom/LLMCache',
    Period=600,
    Statistic='Maximum',
    Threshold=5000,
    AlarmDescription='レスポンス時間の分散異常（サイドチャネルの兆候）'
)
```

**X-Ray トレーシング設定**:

```python
from aws_xray_sdk.core import xray_recorder, patch_all

patch_all()

@xray_recorder.capture('bedrock_cached_inference')
def call_bedrock_with_cache(prompt: str, cache_control: dict | None = None):
    xray_recorder.put_annotation('cache_enabled', cache_control is not None)
    xray_recorder.put_metadata('prompt_prefix_hash', hash(prompt[:1000]))

    response = bedrock.invoke_model(
        modelId='anthropic.claude-3-5-haiku-20241022-v1:0',
        body=json.dumps({'prompt': prompt, 'cache_control': cache_control})
    )

    usage = response.get('usage', {})
    xray_recorder.put_metadata('cache_read_tokens', usage.get('cache_read_input_tokens', 0))
    xray_recorder.put_metadata('cache_write_tokens', usage.get('cache_creation_input_tokens', 0))
    return response
```

**Cost Explorer自動レポート**:

```python
import boto3
from datetime import datetime, timedelta

ce = boto3.client('ce')

response = ce.get_cost_and_usage(
    TimePeriod={
        'Start': (datetime.now() - timedelta(days=1)).strftime('%Y-%m-%d'),
        'End': datetime.now().strftime('%Y-%m-%d')
    },
    Granularity='DAILY',
    Metrics=['UnblendedCost'],
    GroupBy=[
        {'Type': 'SERVICE', 'Key': 'SERVICE'},
        {'Type': 'USAGE_TYPE', 'Key': 'USAGE_TYPE'}
    ]
)

for result in response['ResultsByTime']:
    for group in result['Groups']:
        service = group['Keys'][0]
        cost = float(group['Metrics']['UnblendedCost']['Amount'])
        if cost > 100:
            pass  # SNS通知
```

### コスト最適化チェックリスト

**アーキテクチャ選択**:
- [ ] ~100 req/日 → Lambda + Bedrock (Serverless) - $50-150/月
- [ ] ~1000 req/日 → ECS Fargate + Bedrock (Hybrid) - $300-800/月
- [ ] 10000+ req/日 → EKS + Spot Instances (Container) - $2,000-5,000/月

**リソース最適化**:
- [ ] EC2: Spot Instances優先（最大90%削減、Karpenter自動管理）
- [ ] Reserved Instances: 1年コミットで72%削減（予測可能な負荷）
- [ ] Savings Plans: Compute Savings Plans検討（柔軟性高）
- [ ] Lambda: メモリサイズ最適化（CloudWatch Insights分析）
- [ ] ECS/EKS: アイドルタイムのスケールダウン（夜間0台）

**LLMコスト削減**:
- [ ] Bedrock Batch API: 50%割引（非リアルタイム処理）
- [ ] Prompt Caching: 30-90%削減（システムプロンプト固定）
- [ ] モデル選択: Haiku ($0.25/MTok) vs Sonnet ($3/MTok)
- [ ] トークン数制限: max_tokens設定

**監視・アラート**:
- [ ] AWS Budgets: 月額予算設定（80%で警告）
- [ ] CloudWatch: キャッシュヒット率・タイミング異常
- [ ] Cost Anomaly Detection: 自動異常検知
- [ ] 日次コストレポート: SNS/Slack自動送信

**リソース管理**:
- [ ] 未使用リソース削除: Trusted Advisor活用
- [ ] タグ戦略: 環境別コスト可視化
- [ ] ライフサイクルポリシー: S3古いログ自動削除（30日）
- [ ] 開発環境: 夜間停止（Auto Start/Stop）

## 実験結果（Results）

### アブレーション: プロンプトサイズの影響

著者らはプロンプトサイズを500〜50,000トークンで変化させたアブレーション実験を実施している（論文Section 6.1より）。

| モデル | 500 tokens | 10,000 tokens | 50,000 tokens |
|--------|-----------|--------------|--------------|
| GPT-5.2 | 10-45% | 79-81% | 89% ($0.253→$0.029) |
| Claude Sonnet 4.5 | 10-45% | 78-79% | 88% ($0.667→$0.080) |
| GPT-4o | 10-45% | 46-48% | 54% ($0.414→$0.192) |

プロンプトサイズが大きいほどコスト削減率は線形に増加する。ただし、500トークン以下ではプロバイダーの最小キャッシュトークン数（OpenAI/Anthropicは1,024、Geminiは4,096）を下回り、TTFTが10-18%悪化するケースが観測されている。

### アブレーション: ツール呼び出し回数の影響

ツール呼び出し回数を3〜50で変化させた実験では（論文Section 6.2より）、GPT-5.2で77-81%、GPT-4oで42-53%のコスト削減が安定して得られている。ただし、Claude Sonnet 4.5のTTFT改善は3ツールで19%から50ツールで5%に低下しており、ツール呼び出しが増えるほどキャッシュの恩恵が薄れる傾向が確認された。

## 実運用への応用（Practical Applications）

### キャッシュ戦略の選択指針

本論文の結果から、以下の実運用指針が導出される：

1. **システムプロンプトキャッシュが最も安定**: フルコンテキストキャッシュよりも一貫したコスト削減が得られる
2. **動的ツール定義の回避**: ツール定義を固定し、動的な機能はコード生成で実現する
3. **プレフィックス安定性の確保**: タイムスタンプ、UUID、セッションIDを静的プレフィックスから排除する
4. **セキュリティ監査の実施**: 本論文の手法を用いて利用プロバイダーのキャッシュポリシーを定期的に検証する

### セキュリティ対策の優先度

機密性の高いアプリケーションでは以下の順序で対策を検討すべきである：

1. プロバイダーのキャッシュ共有レベルの確認（公式ドキュメント + 実測）
2. 機密プロンプトをキャッシュ対象外にする（UUIDをプレフィックスに挿入）
3. タイミングモニタリングの導入（異常な応答時間パターンの検知）

## 関連研究（Related Work）

- **Song et al. (2024)**: シミュレーション環境でのタイミング攻撃を研究。ネットワークレイテンシがなく、プロンプト分布の知識が必要で、1トークンあたり200回以上の測定が必要。著者らは現実世界での脅威は低いと判断している。
- **Zheng et al. (2024)**: 同様にシミュレーション設定でのキャッシュサイドチャネルを分析。実際のAPI環境での検証は行っていない。
- **Gu et al. (2025) [本論文]**: 実際の17社のAPIに対して監査を実施した初の研究であり、理論的な脅威分析を実環境で検証した点に独自の貢献がある。

## 制約と限界

著者らは以下の制約を明示している：

- **キャッシュヒットの保証なし**: サーバーのルーティングにより、キャッシュヒット手続きの一部がミスになる可能性がある
- **プロンプト抽出は未実証**: タイミング差からプレフィックスの存在は検出できるが、具体的なプロンプト内容の抽出は実現できていない
- **時点依存**: 2024年9-10月の監査結果であり、各プロバイダーのポリシーは変更されている可能性がある（OpenAIの修正が確認済み）
- **コスト**: 1回の監査に$1.69〜$8.44のAPI費用が必要

## まとめと今後の展望

本論文は、プロンプトキャッシュがコスト削減だけでなくセキュリティ上の懸念を伴うことを実証的に示した点で重要である。7社でグローバルキャッシュ共有が検出され、責任ある開示を通じて5社以上がポリシーを変更したことは、学術研究が業界のセキュリティ向上に直接貢献した好例である。

プロンプトキャッシュを本番環境で活用する際は、コスト削減効果だけでなく、キャッシュ共有のセキュリティリスクも考慮した設計が求められる。

## 参考文献

- **Conference URL**: [https://proceedings.mlr.press/v267/gu25b.html](https://proceedings.mlr.press/v267/gu25b.html)
- **arXiv**: [https://arxiv.org/abs/2502.07776](https://arxiv.org/abs/2502.07776)
- **Code**: [https://github.com/chenchenygu/auditing-prompt-caching](https://github.com/chenchenygu/auditing-prompt-caching)
- **Related Zenn article**: [https://zenn.dev/0h_n0/articles/bebbeff3b550bb](https://zenn.dev/0h_n0/articles/bebbeff3b550bb)
