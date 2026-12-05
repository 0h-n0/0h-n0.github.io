---
layout: post
title: "ICML 2025論文解説: A Unified Approach to Routing and Cascading for LLMs — コスト最適なモデル選択の統一理論"
description: "LLMのルーティングとカスケーディングを線形最適化で統一的に扱うフレームワークの解説"
categories: [blog, paper, conference]
tags: [LLM, routing, cascading, cost-optimization, ICML]
date: 2026-12-06 13:00:00 +0900
source_type: conference
conference: "ICML 2025"
source_url: https://arxiv.org/abs/2410.10347
zenn_article: 524e05e063a248
zenn_url: https://zenn.dev/0h_n0/articles/524e05e063a248
math: true
mermaid: true
target_audience: "修士学生レベル"
---

## 論文概要（Abstract）

本記事は [A Unified Approach to Routing and Cascading for LLMs](https://arxiv.org/abs/2410.10347)（Proceedings of the 42nd International Conference on Machine Learning, PMLR 267:12987-13010, 2025）の解説記事です。

LLMの推論コストを最適化する手法として、**ルーティング**（クエリごとに1つのモデルを選択）と**カスケーディング**（小さいモデルから順に実行し、品質が十分になったら停止）の2つのアプローチが知られています。著者らはこれらを線形最適化問題として統一的に定式化し、両者を組み合わせた**Cascade Routing**フレームワークを提案しています。著者らの報告では、品質推定器（Quality Estimator）の精度がルーティング・カスケーディングの性能を決定する最も重要な要因であり、Cascade Routingは既存手法を大きなマージンで上回るとされています。

この記事は [Zenn記事: 長いコンテキスト×動的ルーティング：RAG・Long Context自動選定の実装パターン](https://zenn.dev/0h_n0/articles/524e05e063a248) の深掘りです。

## 情報源

- **会議名**: ICML 2025（International Conference on Machine Learning）
- **年**: 2025
- **URL**: [https://arxiv.org/abs/2410.10347](https://arxiv.org/abs/2410.10347)
- **Proceedings**: [PMLR 267:12987-13010](https://proceedings.mlr.press/v267/dekoninck25a.html)
- **著者**: Jasper Dekoninck, Maximilian Baader, Martin Vechev（ETH Zurich）
- **コード**: [https://github.com/eth-sri/cascade-routing](https://github.com/eth-sri/cascade-routing)

## カンファレンス情報

**ICMLについて**: ICMLは機械学習分野の最高峰国際会議の1つです。NeurIPS、ICLRと並ぶトップ会議であり、採択率は例年20-25%程度です。本論文はICML 2025のメイントラック（ポスター発表）として採択されています。

## 背景と動機（Background & Motivation）

LLMのAPI利用が一般化する中で、コストと品質のトレードオフをどう最適化するかは実務上の重要課題です。GPT-4oのような高性能モデルは高品質だがコストが高く、Mistral-7Bのような軽量モデルは安価だが品質が劣ります。すべてのクエリに高性能モデルを使うのは非効率であり、クエリの難易度に応じたモデル選択が求められます。

既存手法には3つの課題がありました。第一に、ルーティング戦略の**最適性の形式的証明**が存在しなかったこと。第二に、ルーティングとカスケーディングの**どちらがどの条件で有効か**の理論的整理がなかったこと。第三に、両アプローチを**統一的に扱うフレームワーク**がなかったことです。

Zenn記事で紹介したContext Router（RAG vs Long Context の自動選定）は、広義にはLLMのルーティング問題の一例です。本論文はモデル選択のルーティングを扱いますが、その理論的枠組み—品質推定に基づく線形最適化—はContext Routerの設計にも応用可能です。

## 主要な貢献（Key Contributions）

著者らは以下の3つの貢献を報告しています（論文Section 1より）：

- **貢献1**: カスケーディングに対する新しい最適戦略の導出（Theorem 2）。従来の閾値ベースカスケードが最適となる条件を明示
- **貢献2**: 既存のルーティング戦略が最適であることの形式的証明（Theorem 1）。確率的ルーティングが決定的ルーティングを包含することを示した
- **貢献3**: ルーティングとカスケーディングを統合した**Cascade Routing**フレームワーク（Theorem 3）の提案。両者の一般化であり、理論的に最適

## 技術的詳細（Technical Details）

### ルーティングの線形最適化定式化

ルーティング戦略は確率的写像 $s: \mathcal{X} \to \Delta_k$ として定義されます。ここで $s_i(x)$ はクエリ $x$ に対してモデル $m_i$ を選択する確率です。従来の決定的ルーティング（$s_i(x) \in \{0, 1\}$）はこの特殊ケースです。

最適化問題は以下のように定式化されます（論文Eq. 1）：

$$
\max_s \ \mathbb{E}_{x \in \mathcal{X}} \left[ \sum_{i=1}^{k} s_i(x) \hat{q}_i(x) \right] \quad \text{s.t.} \quad \mathbb{E}_{x \in \mathcal{X}} \left[ \sum_{i=1}^{k} s_i(x) \hat{c}_i(x) \right] \le B
$$

ここで、
- $k$: 利用可能なモデルの数
- $\hat{q}_i(x)$: モデル $m_i$ のクエリ $x$ に対する品質推定値
- $\hat{c}_i(x)$: モデル $m_i$ のクエリ $x$ に対するコスト推定値
- $B$: コスト予算の上限

各クエリに対するモデル選択は、**トレードオフ値** $\tau_i(x, \lambda) = \hat{q}_i(x) - \lambda \hat{c}_i(x)$ を最大化するモデルを選ぶことに帰着します。$\lambda \in \mathbb{R}^+$ は品質とコストのバランスを制御するラグランジュ乗数です。

**Theorem 1（最適ルーティング）**: 最適ルーティング戦略は $s_{\text{opt}} = \gamma \cdot s_{\min}^{\lambda} + (1 - \gamma) \cdot s_{\max}^{\lambda}$ の形式をとります。$s_{\min}^{\lambda}$ と $s_{\max}^{\lambda}$ はそれぞれ、最大トレードオフ値を持つモデルのうち最安と最高コストのものを選ぶ戦略です。$\lambda$ と $\gamma \in [0, 1]$ は検証セットで調整します。

### カスケーディングの定式化

カスケーディングは**逐次的ルーティング**として定式化されます。**スーパーモデル** $M = (m_{i_1}, \dots, m_{i_j})$ はモデルの順序付き集合です。ステップ $j$ では、これまでに実行したモデルの出力を参考に、次のモデルを実行するか停止するかを判断します。

スーパーモデルの品質は以下で定義されます：

$$
\hat{q}_{1:i}^{(j)}(x) = \mathbb{E}_{\hat{q}^{(j)}} \left[ \max(\hat{q}_1^{(j)}(x), \dots, \hat{q}_i^{(j)}(x)) \right]
$$

スーパーモデルのコストは各メンバーのコストの合計 $\hat{c}_M(x) = \sum_{l \in M} \hat{c}_l(x)$ です。

**Theorem 2（最適カスケーディング）**: ルーティングのTheorem 1と同形式で、ステップごとに独立した $\lambda_j$ と共有の $\gamma$ を持ちます。

著者らは、従来の閾値ベースカスケード（FrugalGPT等）が最適となるのは以下の3条件をすべて満たす場合に限ることを示しています（Corollary 1）：
1. コスト推定値がクエリに依存しない
2. 未実行モデルの品質推定値がクエリに依存しない
3. スーパーモデルの品質が最後のモデルの品質と等しい

### Cascade Routing: 統一フレームワーク

Cascade Routingはルーティングとカスケーディングの一般化です。ステップ $j$ において、すでに実行した $j-1$ 個のモデルの出力を踏まえ、**すべてのスーパーモデル**（モデルの順序変更やスキップを含む）から選択します。

**Theorem 3（最適Cascade Routing）**: Theorem 2と同形式で、$\gamma \in \mathbb{R}^+$（非負実数）に拡張されます。

スーパーモデルの数は最大 $2^k$ まで増加しますが、**Lemma 1（負の限界利得による枝刈り）** によりモデル $m$ の限界利得 $\tau_M - \tau_{M \setminus \{m\}} < 0$ が負のとき、$m$ を含むスーパーモデルを探索空間から除外できます。これにより実用的な計算時間を達成しています。

```mermaid
graph TD
    A[クエリ入力] --> B{Cascade Router}
    B -->|Step 1| C[品質・コスト推定]
    C --> D{トレードオフ値 τ 計算}
    D -->|τ最大のモデル選択| E[モデル実行]
    E --> F{品質十分?}
    F -->|Yes: 停止| G[回答出力]
    F -->|No: 次ステップ| H[事後品質推定更新]
    H --> D
    G --> I[メトリクス記録]
```

### アルゴリズムの実装

```python
from dataclasses import dataclass

@dataclass
class ModelSpec:
    """LLMモデルの仕様"""
    name: str
    cost_per_token: float

@dataclass
class CascadeRoutingConfig:
    """Cascade Routingの設定"""
    lambdas: list[float]
    gamma: float

def compute_tradeoff(
    quality_est: float,
    cost_est: float,
    lambda_val: float,
) -> float:
    """トレードオフ値を計算（論文Eq. τ_i(x, λ)）

    Args:
        quality_est: 品質推定値 q̂_i(x)
        cost_est: コスト推定値 ĉ_i(x)
        lambda_val: ラグランジュ乗数 λ

    Returns:
        トレードオフ値 τ_i(x, λ) = q̂_i(x) - λ * ĉ_i(x)
    """
    return quality_est - lambda_val * cost_est

def select_model_routing(
    quality_estimates: list[float],
    cost_estimates: list[float],
    lambda_val: float,
    gamma: float,
) -> int:
    """最適ルーティング戦略（Theorem 1の実装）

    Args:
        quality_estimates: 各モデルの品質推定値リスト
        cost_estimates: 各モデルのコスト推定値リスト
        lambda_val: ラグランジュ乗数
        gamma: 確率的混合パラメータ [0, 1]

    Returns:
        選択されたモデルのインデックス
    """
    import random

    tradeoffs = [
        compute_tradeoff(q, c, lambda_val)
        for q, c in zip(quality_estimates, cost_estimates)
    ]
    max_tradeoff = max(tradeoffs)
    best_indices = [
        i for i, t in enumerate(tradeoffs)
        if abs(t - max_tradeoff) < 1e-9
    ]

    if len(best_indices) == 1:
        return best_indices[0]

    costs_of_best = [(cost_estimates[i], i) for i in best_indices]
    costs_of_best.sort()
    min_cost_idx = costs_of_best[0][1]
    max_cost_idx = costs_of_best[-1][1]

    if random.random() < gamma:
        return min_cost_idx
    return max_cost_idx

def cascade_routing_step(
    quality_estimates: list[list[float]],
    cost_estimates: list[list[float]],
    lambdas: list[float],
    executed: list[int],
    step: int,
) -> int | None:
    """Cascade Routingの1ステップ（Theorem 3の簡略実装）"""
    if step >= len(lambdas) or not quality_estimates[step]:
        return None

    candidates = [i for i in range(len(quality_estimates[step])) if i not in executed]
    if not candidates:
        return None

    cur_q = max((quality_estimates[step][i] for i in executed), default=0.0)
    cur_c = sum(cost_estimates[step][i] for i in executed)
    best_candidate, best_gain = None, compute_tradeoff(cur_q, cur_c, lambdas[step])

    for c in candidates:
        new_q = max(cur_q, quality_estimates[step][c])
        gain = compute_tradeoff(new_q, cur_c + cost_estimates[step][c], lambdas[step])
        if gain > best_gain:
            best_gain, best_candidate = gain, c

    return best_candidate
```

## 実験結果（Results）

### RouterBench評価

著者らはRouterBench（Hu et al., 2024）上で評価を実施しています。RouterBenchは7つのベンチマーク（MMLU、GSM8k、MBPP等）と11モデル（GPT-4からMistral-7Bまで）を含むデータセットです。品質推定器にはノイズ付き線形モデル $\hat{q}_{W,b}(x) = W(q(x) + \epsilon) + b$（$\epsilon \sim \mathcal{N}(0, \sigma^2)$）を使用しています。

評価指標は品質-コスト曲線のAUC（%）です（論文Table 1より）：

| 戦略 | 3モデル（低ノイズ） | 5モデル（低ノイズ） | 11モデル（低ノイズ） |
|------|-------------------|-------------------|-------------------|
| Linear Interp. | 69.6 | 69.2 | 70.5 |
| Routing（Thm. 1） | 79.7 | 81.2 | 83.2 |
| Cascade（閾値ベース） | 80.9 | 82.3 | 84.5 |
| Cascade（Thm. 2） | 81.1 | 83.1 | 84.5 |
| **Cascade Routing** | **82.4** | **84.3** | **87.2** |

著者らの報告では、Cascade Routingは全ベースラインを1-4% AUCで上回り、Linear Interpolationとの比較では13-80%の相対改善とされています。モデル数が増えるほど改善幅が拡大し、ノイズが高いほど改善幅が縮小する傾向が見られます。

### 実世界ベンチマーク

**SWE-Bench**（10モデル、コスト＝レイテンシ秒）での評価では（論文Table 2より）：
- Linear Interpolation: 40.51
- Routing: 40.47
- Cascade（閾値ベース）: 38.52
- Cascade（Theorem 2）: 53.20
- **Cascade Routing: 54.12**

著者らは最大14%の改善と報告しています。ルーティング単独では単純なベースラインと同等であり、閾値ベースのカスケードはバイナリフィードバック（正解/不正解）では $\tau = 0$ か $\tau > 0$ のどちらかに退化するため性能が低下するとされています。

### 品質推定器の重要性

論文Figure 2（5モデル、様々なノイズレベル）の分析では、事前品質推定（$\sigma_{\text{ante}}$）のノイズが大きいとルーティングの性能が最も低下し、事後品質推定（$\sigma_{\text{post}}$）のノイズが大きいとカスケーディングの性能が最も低下することが示されています。Cascade Routingは両方の推定器を活用するため、片方のノイズが高くてもある程度ロバストです。

### 計算コスト

枝刈り（Lemma 1）により、約40モデルまでは1秒以内で処理可能です。Max-Depth変種（深さ≤3）では約80モデルまで対応できると報告されています（論文Appendix Fより）。

## 実装のポイント（Implementation）

**品質推定器の設計が最重要**: 論文の実験を通じた一貫した知見として、品質推定器の精度がルーティング性能を決定する最大の要因です。ロジスティック回帰でトークンの対数確率を特徴量とする軽量な推定器でも、低〜中ノイズレベルでは十分な性能が得られています。

**$\lambda$ と $\gamma$ の調整**: 検証セットでコスト予算 $B$ を最安モデルから最高コストモデルまでスイープし、各予算でのAUCを最大化する $\lambda$ と $\gamma$ を探索します。グリッドサーチまたはバイナリサーチが実用的です。

**枝刈りの実装**: Lemma 1の負の限界利得チェックにより、$2^k$ の探索空間を大幅に削減できます。モデル数が10程度であれば枝刈りなしでも実用的ですが、40以上では必須です。

**Context Routerへの応用**: Zenn記事のContext Router（RAG vs Long Context選択）は、本論文の2モデルルーティングの特殊ケースと見なせます。RAGを「低コスト・中品質モデル」、Long Contextを「高コスト・高品質モデル」に対応させ、$\tau_{\text{RAG}}(x, \lambda) = \hat{q}_{\text{RAG}}(x) - \lambda \hat{c}_{\text{RAG}}(x)$ と $\tau_{\text{LC}}(x, \lambda) = \hat{q}_{\text{LC}}(x) - \lambda \hat{c}_{\text{LC}}(x)$ のトレードオフ比較として定式化できます。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

Cascade Routingを本番環境に導入する場合のAWS構成を示します。ルーティングロジック自体は軽量（1秒以内）ですが、品質推定器の推論と複数LLMの呼び出しが主なコスト要因です。

**トラフィック量別の推奨構成**:

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト | 主要サービス |
|------|--------------|---------|-----------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $50-200 | Lambda + Bedrock + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $400-1,000 | Lambda + ECS Fargate + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $2,500-6,000 | EKS + Karpenter + EC2 Spot |

**Small構成の詳細**（月額$50-200）:
- **Lambda**: 品質推定器の推論 + ルーティングロジック、1GB RAM ($20/月)
- **Bedrock**: Claude 3.5 Haiku（低コストモデル） + Claude Sonnet 5.5（高品質モデル）、Cascade構成 ($100-150/月)
- **DynamoDB**: ルーティング判定ログ + 品質推定キャッシュ ($10/月)
- **CloudWatch**: 基本監視 ($5/月)

**コスト削減テクニック**:
- Cascade Routing自体がコスト削減手法: 全クエリに高品質モデルを使う場合と比較してコスト大幅削減
- Bedrock Batch API: 非リアルタイム処理で50%削減
- Prompt Caching: 繰り返しクエリで30-90%削減
- Spot Instances: 品質推定器ホスティングで最大90%削減

**コスト試算の注意事項**:
- 上記は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値です
- Bedrockのモデル料金はモデル選択により大きく変動します
- 最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認してください

### Terraformインフラコード

**Small構成（Serverless）: Lambda + Bedrock + DynamoDB**

```hcl
# --- IAMロール（最小権限） ---
resource "aws_iam_role" "cascade_router" {
  name = "cascade-router-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "bedrock_multi_model" {
  role = aws_iam_role.cascade_router.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect = "Allow"
      Action = [
        "bedrock:InvokeModel",
        "bedrock:InvokeModelWithResponseStream"
      ]
      Resource = [
        "arn:aws:bedrock:ap-northeast-1::foundation-model/anthropic.claude-3-5-haiku*",
        "arn:aws:bedrock:ap-northeast-1::foundation-model/anthropic.claude-sonnet-5-5*"
      ]
    }]
  })
}

# --- Lambda: Cascade Routerロジック ---
resource "aws_lambda_function" "cascade_router" {
  filename      = "cascade_router.zip"
  function_name = "cascade-router"
  role          = aws_iam_role.cascade_router.arn
  handler       = "index.handler"
  runtime       = "python3.12"
  timeout       = 120
  memory_size   = 1024

  environment {
    variables = {
      DYNAMODB_TABLE    = aws_dynamodb_table.routing_log.name
      MODEL_CHEAP       = "anthropic.claude-3-5-haiku-20241022-v1:0"
      MODEL_EXPENSIVE   = "anthropic.claude-sonnet-5-5-20261015-v1:0"
      LAMBDA_PARAM      = "0.5"
      GAMMA_PARAM       = "0.7"
    }
  }
}

# --- DynamoDB: ルーティング判定ログ ---
resource "aws_dynamodb_table" "routing_log" {
  name         = "cascade-routing-log"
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

# --- CloudWatch: コスト監視 ---
resource "aws_cloudwatch_metric_alarm" "routing_cost" {
  alarm_name          = "cascade-routing-cost-spike"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "Duration"
  namespace           = "AWS/Lambda"
  period              = 3600
  statistic           = "Sum"
  threshold           = 200000
  alarm_description   = "Cascade Router実行時間異常（Cascadeステップ増加の可能性）"

  dimensions = {
    FunctionName = aws_lambda_function.cascade_router.function_name
  }
}
```

Large構成ではEKS + Karpenter（Spot優先）で品質推定器をホスティングし、AWS Budgetsで月額予算アラートを設定します。

**セキュリティ**: 本番ではEKSエンドポイントをプライベート化、Bedrock IAMは使用モデルARNに限定、$\lambda$/$\gamma$パラメータはSecrets Managerで管理、全ストレージKMS暗号化、CloudTrail有効化を推奨します。

### 運用・監視設定

CloudWatch Logs InsightsでCascade深度とエスカレーション率を1時間単位で集計し、エスカレーション率50%超過時にアラーム通知を設定します。X-Rayでは各ステップの品質推定値・深度をアノテーション記録します。

### コスト最適化チェックリスト

- [ ] トラフィック量でアーキテクチャ選択（Serverless $50-200 / Hybrid $400-1,000 / Container $2,500-6,000）
- [ ] Spot Instances活用（品質推定器ホスティング、最大90%削減）
- [ ] Reserved Instances（予測可能負荷、72%削減）
- [ ] 品質推定器の精度向上（エスカレーション率15-25%目標）
- [ ] Bedrock Batch API（非リアルタイム50%削減）+ Prompt Caching（30-90%削減）
- [ ] Haiku→Sonnet→Opusの3段Cascade構成
- [ ] AWS Budgets + Cost Anomaly Detection + 日次レポート
- [ ] DynamoDBログTTL設定（30日）、品質推定モデル月次再学習

## 関連研究（Related Work）

- **FrugalGPT**（Chen et al., 2023）: LLMカスケーディングの先駆的研究。閾値ベースの判定で安価なモデルから順に試行する。本論文はFrugalGPTが最適となる条件を明示し、一般的なケースでは準最適であることを示した
- **RouterBench**（Hu et al., 2024）: LLMルーティングのベンチマーク。7ベンチマーク×11モデルの組み合わせで品質とコストを測定。本論文の主要な評価基盤
- **Self-Route**（Google DeepMind, EMNLP 2024）: RAG vs Long Contextの選択をLLM自身の判断で行う。本論文のルーティングは同じ問題を品質推定器ベースで解決するアプローチ

## まとめと今後の展望

著者らは、ルーティングとカスケーディングを線形最適化で統一的に定式化し、Cascade Routingが理論的に最適であることを証明しました。RouterBenchで全ベースラインを1-4% AUC上回り、SWE-Benchでは最大14%改善が報告されています。

実務への示唆として、**品質推定器の設計**がシステム全体の性能を決定するという知見は、Zenn記事のContext Router（RAG vs Long Context選択）にも適用可能です。Pre-RouteやSelf-Routeは本論文の品質推定器に相当し、その精度向上がContext Router全体の改善に直結します。

## 参考文献

- **Conference URL**: [PMLR 267:12987-13010](https://proceedings.mlr.press/v267/dekoninck25a.html)
- **arXiv**: [https://arxiv.org/abs/2410.10347](https://arxiv.org/abs/2410.10347)
- **Code**: [https://github.com/eth-sri/cascade-routing](https://github.com/eth-sri/cascade-routing)
- **Related Zenn article**: [https://zenn.dev/0h_n0/articles/524e05e063a248](https://zenn.dev/0h_n0/articles/524e05e063a248)
