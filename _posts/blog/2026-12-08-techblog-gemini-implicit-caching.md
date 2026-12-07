---
layout: post
title: "Gemini 2.5の暗黙キャッシュ（Implicit Caching）で設定不要のコスト削減を実現する"
description: "Google Gemini 2.5で導入された暗黙キャッシュの仕組み・割引率・明示キャッシュとの使い分けを解説"
categories: [blog, tech_blog]
tags: [gemini, context-caching, implicit-caching, cost-optimization, llm, api]
date: 2026-12-08 09:00:00 +0900
source_type: tech_blog
source_domain: developers.googleblog.com
source_url: https://developers.googleblog.com/en/gemini-2-5-models-now-support-implicit-caching/
zenn_article: bebbeff3b550bb
zenn_url: https://zenn.dev/0h_n0/articles/bebbeff3b550bb
math: true
mermaid: true
target_audience: "修士学生レベル"
---

## ブログ概要（Summary）

本記事は [https://developers.googleblog.com/en/gemini-2-5-models-now-support-implicit-caching/](https://developers.googleblog.com/en/gemini-2-5-models-now-support-implicit-caching/) の解説記事です。

Google は2025年5月8日、Gemini 2.5モデルにおいて**暗黙キャッシュ（Implicit Caching）**の提供を開始したと発表した。暗黙キャッシュとは、開発者がキャッシュオブジェクトを明示的に作成しなくても、同じプレフィックスを持つリクエストが自動的にキャッシュヒットの対象になる仕組みである。Googleはこれにより、キャッシュされたトークンに対して**75%のトークン割引**を提供するとしている。さらに、Vertex AI環境では2025年10月の発表で**最大90%の割引**が適用されると報告されている。

この記事は [Zenn記事: Claude・OpenAI・GeminiのプロンプトキャッシュでLLM APIコストを最大95%削減する実装手法](https://zenn.dev/0h_n0/articles/bebbeff3b550bb) の深掘りです。

## 情報源

- **種別**: 企業テックブログ（Google Developers Blog）
- **URL**: [https://developers.googleblog.com/en/gemini-2-5-models-now-support-implicit-caching/](https://developers.googleblog.com/en/gemini-2-5-models-now-support-implicit-caching/)
- **組織**: Google（Gemini API チーム）
- **著者**: Logan Kilpatrick, Group Product Manager
- **発表日**: 2025年5月8日
- **補足情報源**: [Vertex AI Context Caching ブログ](https://cloud.google.com/blog/products/ai-machine-learning/vertex-ai-context-caching)（2025年10月16日）

## 技術的背景（Technical Background）

### なぜ暗黙キャッシュが必要だったのか

LLM APIにおけるプロンプトキャッシュは、繰り返しリクエストの入力トークンコストを大幅に削減する技術である。Googleは2024年5月にGemini APIで明示キャッシュ（Explicit Caching）を業界に先駆けて提供を開始したと述べている。しかし、明示キャッシュには以下の課題があった。

1. **開発者の負担**: `CachedContent`オブジェクトを作成・管理・削除する追加コードが必要
2. **ストレージ課金**: キャッシュの保持期間に応じた時間単位のストレージ料金が発生
3. **TTL管理**: 適切な有効期間を設計・設定する必要がある
4. **導入障壁**: キャッシュの恩恵を受けるために既存コードの変更が必要

暗黙キャッシュは、これらの課題をすべて解消することを目的として設計されている。コード変更なしで自動的にコスト削減が適用されるため、開発者は既存のAPIコールをそのまま利用できる。

### 学術研究との関連

プロンプトキャッシュの概念は、KVキャッシュ（Key-Value Cache）の再利用に基づいている。Yale大学のGimらによる「Prompt Cache: Modular Attention Reuse for Low-Latency Inference」（arXiv:2311.04934、MLSys 2024）では、異なるプロンプト間でAttention状態を再利用する手法が提案されている。Googleの暗黙キャッシュは、このプレフィックスベースのKVキャッシュ再利用をAPI レベルでプロバイダー側が管理する形で実現したものと位置付けられる。

## 実装アーキテクチャ（Architecture）

### 暗黙キャッシュの動作原理

```mermaid
graph TB
    subgraph リクエスト処理
        A[APIリクエスト受信] --> B{プレフィックス<br/>一致チェック}
        B -->|一致あり| C[キャッシュヒット<br/>75-90%割引適用]
        B -->|一致なし| D[通常処理<br/>標準料金]
        C --> E[キャッシュ済みKVテンソル再利用]
        D --> F[KVテンソル新規計算]
        E --> G[残りトークンのみ計算]
        F --> H[全トークン計算]
        G --> I[レスポンス返却]
        H --> I
    end
```

Googleのブログによると、暗黙キャッシュは以下の仕組みで動作する。

1. **プレフィックスマッチ**: リクエストが送信されると、システムは過去のリクエストとの共通プレフィックスを自動的に検出する。Googleは「リクエストが以前のリクエストのいずれかと共通プレフィックスを共有している場合、キャッシュヒットの対象となる」と説明している
2. **自動割引適用**: キャッシュヒットが発生すると、キャッシュされたトークン分の割引が自動的に適用される
3. **使用状況の確認**: `usage_metadata`の`cached_content_token_count`フィールドでキャッシュヒットしたトークン数を確認できる

### 暗黙キャッシュと明示キャッシュの比較

Googleは暗黙キャッシュと明示キャッシュの2つのモードを提供している。両者の違いを以下に整理する。

| 項目 | 暗黙キャッシュ（Implicit） | 明示キャッシュ（Explicit） |
|------|--------------------------|--------------------------|
| **設定** | 不要（自動有効化） | `CachedContent`オブジェクト作成が必要 |
| **対象モデル** | Gemini 2.5以降 | Gemini 2.0 / 2.5 |
| **割引率（Gemini API）** | 75% | 75% |
| **割引率（Vertex AI）** | 最大90% | 最大90% |
| **キャッシュ書込コスト** | なし（標準入力料金のみ） | なし（標準入力料金で作成） |
| **ストレージ課金** | なし | 時間単位（100万トークンあたりの時間料金） |
| **キャッシュ保持** | ベストエフォート（24時間以内に削除） | TTL指定（保証あり） |
| **ヒット保証** | なし | あり |
| **最小トークン数** | Flash: 1,024 / Pro: 2,048 | 2,048（モデルにより異なる） |
| **CMEK対応** | 非対応 | 対応（Vertex AI） |

**注意**: Gemini APIでは75%割引、Vertex AIでは最大90%割引と、プラットフォームによって割引率が異なる。この差異はGoogleの公式ブログ間で確認できるが、両者の正確な適用条件についてはGoogleの最新料金ページを確認することを推奨する。

### Gemini API での暗黙キャッシュ実装例

```python
# gemini_implicit_cache.py
from google import genai

client = genai.Client()

system_instruction = """あなたは技術文書分析のエキスパートです。
以下のドキュメントに基づいて、正確かつ詳細に回答してください。

[ここに数千トークンの技術ドキュメントを配置]
"""

# 1回目のリクエスト（キャッシュ書込は暗黙的に発生）
response_1 = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="このドキュメントの主要な技術要素を列挙してください",
    config={"system_instruction": system_instruction},
)

# キャッシュ利用状況を確認
usage_1 = response_1.usage_metadata
print(f"入力トークン: {usage_1.prompt_token_count}")
if hasattr(usage_1, "cached_content_token_count"):
    print(f"キャッシュヒット: {usage_1.cached_content_token_count} tokens")

# 2回目のリクエスト（同じプレフィックス → キャッシュヒット対象）
response_2 = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="セキュリティに関連する部分を詳しく解説してください",
    config={"system_instruction": system_instruction},
)

usage_2 = response_2.usage_metadata
if hasattr(usage_2, "cached_content_token_count"):
    cached = usage_2.cached_content_token_count
    total = usage_2.prompt_token_count
    hit_rate = cached / total if total > 0 else 0
    print(f"キャッシュヒット率: {hit_rate:.1%}")
    print(f"キャッシュトークン: {cached} / {total}")
```

### 明示キャッシュ（保証が必要な場合）

```python
# gemini_explicit_cache.py
from google import genai
from google.genai import types

client = genai.Client()

# 1. キャッシュオブジェクトを作成（TTL指定で保持を保証）
cache = client.caches.create(
    model="gemini-2.5-flash",
    config=types.CreateCachedContentConfig(
        display_name="tech-doc-cache",
        system_instruction="あなたは技術文書分析のエキスパートです。",
        contents=[
            types.Content(
                role="user",
                parts=[types.Part(text="[大規模な技術ドキュメント]")],
            ),
        ],
        ttl="7200s",  # 2時間
    ),
)
print(f"キャッシュ作成: {cache.name}")
print(f"トークン数: {cache.usage_metadata.total_token_count}")

# 2. キャッシュを使って生成（確実にヒット）
response = client.models.generate_content(
    model="gemini-2.5-flash",
    contents="主要な技術要素を列挙してください",
    config=types.GenerateContentConfig(cached_content=cache.name),
)

# 3. 不要になったらキャッシュを削除（ストレージ課金を停止）
client.caches.delete(name=cache.name)
```

### キャッシュヒット率を高めるプロンプト設計

Googleのブログでは、暗黙キャッシュのヒット率を高めるための設計原則として以下を推奨している。

```mermaid
graph TB
    subgraph キャッシュ対象（先頭に配置）
        A[システムプロンプト<br/>変更頻度: 低]
        B[参照ドキュメント<br/>セッション内固定]
        C[ツール定義<br/>変更頻度: 低]
    end
    subgraph 非キャッシュ（末尾に配置）
        D[ユーザー入力<br/>毎回変化]
    end
    A --> B --> C --> D
```

1. **安定したコンテンツを先頭に**: システムプロンプト、ドキュメント、ツール定義など変更頻度の低いコンテンツをリクエストの先頭に配置する
2. **変動するコンテンツを末尾に**: ユーザーの質問や動的データはリクエストの末尾に配置する
3. **小さく頻繁に変わる部分はキャッシュ対象外に**: タイムスタンプやセッションIDなどの動的値をプレフィックスに含めない

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

Gemini APIの暗黙キャッシュをAWSインフラ上のアプリケーションから活用する構成を示す。Gemini APIはGoogle側でホストされるため、AWS側はクライアントアプリケーションの実行環境とモニタリングを担う。

**トラフィック量別の推奨構成**:

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト | 主要サービス |
|------|--------------|---------|-----------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $30-80 | Lambda + API Gateway + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $200-500 | Lambda + ECS Fargate + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $1,000-3,000 | EKS + Karpenter + EC2 Spot |

**注**: 上記コストにはGemini API利用料金は含まれない。Gemini APIの料金は別途Googleへの支払いとなる。

**Small構成の詳細**（月額$30-80、Gemini API料金別）:
- **Lambda**: 512MB RAM, 30秒タイムアウト ($15/月)
- **API Gateway**: REST API ($5/月)
- **DynamoDB**: On-Demand、キャッシュヒット率記録用 ($5/月)
- **CloudWatch**: 基本監視 ($5/月)

**Medium構成の詳細**（月額$200-500、Gemini API料金別）:
- **Lambda**: イベント駆動処理 ($30/月)
- **ECS Fargate**: 0.5 vCPU, 1GB RAM × 2タスク ($120/月)
- **ElastiCache Redis**: cache.t3.micro、プロンプトハッシュ管理 ($15/月)
- **Application Load Balancer**: ($20/月)

**Large構成の詳細**（月額$1,000-3,000、Gemini API料金別）:
- **EKS**: コントロールプレーン ($72/月)
- **EC2 Spot Instances**: c6i.xlarge × 2-4台 ($300/月)
- **Karpenter**: 自動スケーリング（追加コストなし）
- **ElastiCache Redis**: cache.r6g.large ($250/月)

**コスト試算の注意事項**:
- 上記は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値
- 実際のコストはトラフィックパターン、リージョン、バースト使用量により変動する
- Gemini API料金は別途発生し、暗黙キャッシュのヒット率により大幅に変動する
- 最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認を推奨

### Terraformインフラコード

**Small構成（Serverless）の主要リソース**:

```hcl
# --- Lambda関数（Gemini APIプロキシ） ---
resource "aws_lambda_function" "gemini_proxy" {
  filename      = "lambda.zip"
  function_name = "gemini-cache-proxy"
  role          = aws_iam_role.lambda_gemini.arn
  handler       = "index.handler"
  runtime       = "python3.12"
  timeout       = 60
  memory_size   = 512

  environment {
    variables = {
      GEMINI_API_KEY_SECRET = aws_secretsmanager_secret.gemini_api_key.name
      DYNAMODB_TABLE        = aws_dynamodb_table.cache_metrics.name
      GEMINI_MODEL          = "gemini-2.5-flash"
    }
  }
}

# --- DynamoDB（キャッシュヒット率メトリクス記録） ---
resource "aws_dynamodb_table" "cache_metrics" {
  name         = "gemini-cache-metrics"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "request_id"
  range_key    = "timestamp"

  attribute {
    name = "request_id"
    type = "S"
  }
  attribute {
    name = "timestamp"
    type = "S"
  }
  ttl {
    attribute_name = "expire_at"
    enabled        = true
  }
}
```

IAMロールはLambda実行権限、DynamoDB読み書き権限、Secrets Managerアクセス権限の最小権限で構成する。Gemini APIキーはSecrets Managerに格納し、環境変数へのハードコードは禁止する。

### 運用・監視設定

**キャッシュヒット率モニタリング（Python）**:

```python
import json
import logging
import boto3
from dataclasses import dataclass

logger = logging.getLogger(__name__)
cloudwatch = boto3.client("cloudwatch")


@dataclass
class GeminiCacheMetrics:
    total_tokens: int
    cached_tokens: int
    model: str

    @property
    def hit_rate(self) -> float:
        return self.cached_tokens / self.total_tokens if self.total_tokens else 0.0

    @property
    def estimated_saving_ratio(self) -> float:
        """暗黙キャッシュによるコスト削減率の推定（75%割引前提）"""
        return self.hit_rate * 0.75


def publish_cache_metrics(metrics: GeminiCacheMetrics) -> None:
    """CloudWatchにキャッシュメトリクスを送信"""
    cloudwatch.put_metric_data(
        Namespace="Gemini/CacheMetrics",
        MetricData=[
            {
                "MetricName": "CacheHitRate",
                "Value": metrics.hit_rate,
                "Unit": "None",
                "Dimensions": [{"Name": "Model", "Value": metrics.model}],
            },
        ],
    )
    logger.info(json.dumps({
        "event": "gemini_cache_metrics",
        "hit_rate": round(metrics.hit_rate, 3),
        "cached_tokens": metrics.cached_tokens,
    }))
```

### コスト最適化チェックリスト

**アーキテクチャ選択（トラフィック量で判断）**:
- [ ] ~100 req/日 → Lambda + API Gateway (Serverless) - $30-80/月
- [ ] ~1,000 req/日 → ECS Fargate (Hybrid) - $200-500/月
- [ ] 10,000+ req/日 → EKS + Spot (Container) - $1,000-3,000/月

**Gemini APIコスト最適化**:
- [ ] 暗黙キャッシュ: 安定プレフィックスをリクエスト先頭に配置
- [ ] 明示キャッシュ: バッチ処理で確実なヒットが必要な場合に使用
- [ ] モデル選択: Flash（コスト重視）vs Pro（品質重視）
- [ ] 最小トークン数の確認: Flash 1,024 / Pro 2,048
- [ ] キャッシュヒット率のモニタリング（目標: 60%以上）

**プロンプト設計**:
- [ ] システムプロンプトをリクエスト先頭に固定
- [ ] タイムスタンプ・UUID・セッションIDをプレフィックスから排除
- [ ] ツール定義の順序を固定
- [ ] ユーザー入力をリクエスト末尾に配置

**AWSリソース最適化**:
- [ ] Lambda: メモリサイズ最適化（CloudWatch Insights分析）
- [ ] EC2: Spot Instances優先（Karpenter自動管理）
- [ ] ElastiCache: プロンプトハッシュでクライアント側キャッシュ
- [ ] DynamoDB: On-Demand（低トラフィック）/ Provisioned（高トラフィック）

**監視・アラート**:
- [ ] CloudWatch: キャッシュヒット率アラーム（50%未満で警告）
- [ ] AWS Budgets: 月額予算設定
- [ ] Cost Anomaly Detection: 自動異常検知
- [ ] 日次コストレポート: Gemini API + AWS合算

## パフォーマンス最適化（Performance）

### コスト計算例

Gemini 2.5 Flash（Gemini API）を使用した場合のコスト比較を示す。Google公式ドキュメントに基づく2025年時点の料金を使用する。

**前提条件**:
- システムプロンプト: 5,000トークン（固定）
- ユーザー入力: 500トークン（毎回変動）
- 1日100リクエスト、月間3,000リクエスト

**キャッシュなしの場合**:

$$C_{\text{no\_cache}} = 3{,}000 \times 5{,}500 \times R_{\text{input}}$$

**暗黙キャッシュあり（ヒット率80%想定）の場合**:

$$C_{\text{cache}} = 3{,}000 \times \left( 500 \times R_{\text{input}} + 5{,}000 \times 0.8 \times 0.25 \times R_{\text{input}} + 5{,}000 \times 0.2 \times R_{\text{input}} \right)$$

ここで $R_{\text{input}}$ はGemini 2.5 Flashの入力トークン単価、0.25は75%割引後の倍率、0.8はキャッシュヒット率、0.2はキャッシュミス率である。

簡略化すると:

$$C_{\text{cache}} = 3{,}000 \times (500 + 1{,}000 + 1{,}000) \times R_{\text{input}} = 3{,}000 \times 2{,}500 \times R_{\text{input}}$$

$$\frac{C_{\text{cache}}}{C_{\text{no\_cache}}} = \frac{2{,}500}{5{,}500} \approx 0.45$$

つまり、80%のキャッシュヒット率で約**55%のコスト削減**が見込まれる。暗黙キャッシュでは書込コストが発生しないため、ヒットした分がそのまま割引に直結する。

### Vertex AIとの比較

Vertex AIでは最大90%割引が適用されるため、同じ条件でさらに大きな削減が期待できる。

$$C_{\text{vertex}} = 3{,}000 \times (500 + 5{,}000 \times 0.8 \times 0.10 + 5{,}000 \times 0.2) \times R_{\text{input}}$$

$$= 3{,}000 \times (500 + 400 + 1{,}000) \times R_{\text{input}} = 3{,}000 \times 1{,}900 \times R_{\text{input}}$$

$$\frac{C_{\text{vertex}}}{C_{\text{no\_cache}}} = \frac{1{,}900}{5{,}500} \approx 0.35$$

Vertex AIでは約**65%のコスト削減**となる。ただし、Vertex AIには別途プラットフォーム利用料金が発生する場合がある。

## 運用での学び（Production Lessons）

### 暗黙キャッシュの制約と注意点

1. **ヒット保証がない**: 暗黙キャッシュはベストエフォートであり、キャッシュヒットは保証されない。Googleはキャッシュの保持期間を「24時間以内に削除」としており、負荷状況や再利用頻度によっては短時間で削除される可能性がある

2. **プレフィックス完全一致が必要**: 先頭から1トークンでも異なるとキャッシュミスとなる。Zenn記事で解説されている通り、動的値（タイムスタンプ、リクエストID等）がプレフィックスに含まれるとキャッシュは機能しない

3. **モデル間のキャッシュ非共有**: あるモデルで作成されたキャッシュは、別のモデルでは利用できない。例えばGemini 2.5 Flashのキャッシュは2.5 Proでは再利用されない

4. **末尾トークンの通常課金**: Googleの公式ドキュメントによると、各リクエストの末尾の一定数のトークン（2,050トークン程度）は常に通常料金で処理される。短い入力の場合はキャッシュの恩恵が薄くなる

### バッチ処理での使い分け

暗黙キャッシュはリアルタイムのインタラクティブなユースケースに適している。一方、バッチ処理で確実にキャッシュヒットを保証したい場合は明示キャッシュを使用すべきである。

| ユースケース | 推奨キャッシュ | 理由 |
|-------------|--------------|------|
| チャットボット | 暗黙 | 連続対話でプレフィックスが共有される |
| ドキュメントQA | 暗黙 | 同一ドキュメントへの複数質問 |
| バッチ分析（数百件） | 明示 | ヒット保証が必要、ストレージ料金は安価 |
| 1回限りの分析 | なし | 再利用がないためキャッシュ不要 |

## 学術研究との関連（Academic Connection）

Googleの暗黙キャッシュは、以下の学術研究と関連している。

- **Prompt Cache（Gim et al., MLSys 2024）**: プロンプト間でAttention状態を再利用する手法を提案。Googleの暗黙キャッシュはこの概念をAPIレベルで実現したものと解釈できる
- **Auditing Prompt Caching（Gu et al., ICML 2025）**: APIプロバイダーのキャッシュ動作を外部から監査する研究。GoogleのGemini 1.5 Flashではキャッシュが検出されなかったと報告されており、当時はまだ暗黙キャッシュが導入されていなかった可能性がある
- **Don't Break the Cache（Lumer et al., 2026）**: エージェントワークロードにおけるプロンプトキャッシュの評価。Gemini 2.5 Proのキャッシュによるコスト削減は28-41%と報告されており、他プロバイダー（OpenAI: 46-81%、Anthropic: 78-79%）と比較して控えめな結果となっている

## まとめと実践への示唆

Googleの暗黙キャッシュは、コード変更なしでLLM APIコストを削減できる点が最大の利点である。開発者の対応としては、プレフィックスの安定性を確保するプロンプト設計が最も重要であり、`cached_content_token_count`フィールドを継続的にモニタリングしてヒット率を最適化すべきである。確実なヒットが必要なバッチ処理には明示キャッシュ、インタラクティブなユースケースには暗黙キャッシュという使い分けが実践的な指針となる。

## 参考文献

- **Blog URL**: [Gemini 2.5 Models now support implicit caching](https://developers.googleblog.com/en/gemini-2-5-models-now-support-implicit-caching/)
- **Vertex AI Blog**: [Save costs with Vertex AI context caching](https://cloud.google.com/blog/products/ai-machine-learning/vertex-ai-context-caching)
- **Gemini API Docs**: [Context Caching](https://ai.google.dev/gemini-api/docs/caching)
- **Related Papers**: [Prompt Cache: Modular Attention Reuse (arXiv:2311.04934)](https://arxiv.org/abs/2311.04934)
- **Related Zenn article**: [Claude・OpenAI・GeminiのプロンプトキャッシュでLLM APIコストを最大95%削減する実装手法](https://zenn.dev/0h_n0/articles/bebbeff3b550bb)
