---
layout: post
title: "NeurIPS 2024論文解説: Grammar-Aligned Decoding — 制約付きデコーディングの分布歪みを解消するASApアルゴリズム"
description: "LLMの構造化出力における制約デコーディングがモデル分布を歪める問題を分析し、ASApアルゴリズムによる解決策を提案したNeurIPS 2024論文の解説"
categories: [blog, paper, conference]
tags: [constrained-decoding, structured-output, NeurIPS, LLM, JSON-schema, prompt-engineering]
date: 2026-12-31 09:00:00 +0900
source_type: conference
conference: NeurIPS 2024
source_url: https://arxiv.org/abs/2405.21047
zenn_article: c04551cef112ae
zenn_url: https://zenn.dev/0h_n0/articles/c04551cef112ae
math: true
mermaid: true
target_audience: "修士学生レベル"
---

## 論文概要

本記事は [Grammar-Aligned Decoding](https://arxiv.org/abs/2405.21047)（NeurIPS 2024）の解説記事です。
この記事は [Zenn記事: 実践プロンプトエンジニアリング2026](https://zenn.dev/0h_n0/articles/c04551cef112ae) の深掘りです。

文法制約付きデコーディング（Grammar-Constrained Decoding, GCD）は、各ステップで文法に反するトークンを除外することで、出力が文法を満たすことを保証します。著者らは、この「貪欲なマスキング」によって出力の確率分布がLLM本来の分布から歪み、文法的には正しくても品質が落ちると指摘しています。本論文はASAp（Adaptive Sampling with Approximate Expected Futures）を提案し、文法を満たす保証を保ちながら、文法で条件付けたLLMの分布に近い出力を生成することを目指しています。

## 情報源

- **種別**: カンファレンス論文（NeurIPS 2024）
- **タイトル**: Grammar-Aligned Decoding
- **著者**: Kanghee Park, Jiayu Wang, Taylor Berg-Kirkpatrick, Nadia Polikarpova, Loris D'Antoni
- **所属**: University of Wisconsin-Madison, University of California San Diego
- **arXiv**: [2405.21047](https://arxiv.org/abs/2405.21047)（cs.AI, 2024年5月投稿）

## カンファレンス情報

NeurIPS（Conference on Neural Information Processing Systems）は機械学習分野の主要な国際会議です。本記事で参照したarXiv版の本文からは採択の記載を確認できませんでした。NeurIPS 2024での採択は、タスク指定の情報として扱い、会議の公式サイトで確認してください。

## 背景と動機

### 制約デコーディングの現状

LLMの出力をJSONや特定の文法に従わせる需要は高く、プロンプトエンジニアリングの実務でも構造化出力は中心的な課題です。代表的な手法は、各ステップで文法の接頭辞として許されないトークンの確率を0にし、残りを正規化してサンプリングする方法です。実装が単純で、出力の文法適合性を100%保証できることが利点です。

### なぜ分布が歪むのか

問題は、マスキングが「その時点で文法に違反しないか」だけを見て、「その後に文法を満たす続きが存在する確率」を無視する点にあります。論文のExample 2（v4の本文で確認、モデルはMixtral-8x7B-Instruct-v0.1）では、LLM単体に「0と1からなる文字列」を生成させると、1で終わる出力が約90%になります。一方、文法制約付きで「末尾が1の二値列」を生成させると、最初のトークンで0と1がほぼ同じ確率で選ばれます。いったん0を選ぶと、文法上は残っていても、低確率の「00000」しか続けられない経路に入ります。著者らは、この結果GCDは1で終わる出力を約30%しか生成せず、LLMのプロンプト遵守能力を損なうと報告しています（Example 3）。

つまり、マスキングは「可能性がある経路」と「実際に文法を満たす確率が高い経路」を区別できないため、確率の大きい選択肢を不当に軽く、小さい選択肢を不当に重く扱います。

## 主要な貢献

- **目標分布の定式化**: 文法 $G$ を満たす系列について、LLMの確率 $P$ に比例する分布 $Q^{P,G}$ を明示し、GCDがそこから系統的にずれることを示しました。
- **ASApアルゴリズム**: 期待将来文法性（EFG）を、過去にサンプルした系列の履歴から逐次的に上界近似する手法を提案しました。
- **理論的性質**: 著者らは、近似が上界となること、サンプル数の増加とともに真の値に収束することを示したと述べています。
- **実験**: 構文を含むベンチマークで、GCDより元のLLM分布に沿った出力が得られると報告しています。ただし後述のとおり、ベンチマークごとに結果の差は一様ではありません。

## 技術的詳細

### 記号の定義

| 記号 | 意味 |
|------|------|
| $P(w_i \mid w_{1:i-1})$ | LLMが接頭辞 $w_{1:i-1}$ の後にトークン $w_i$ を出す条件付き確率 |
| $\mathcal{L}(G)$ | 文法 $G$ が生成する言語（完成した系列の集合） |
| $\mathcal{L}_{\mathrm{prefix}}(G)$ | 文法 $G$ の接頭辞言語（完成可能な途中経過の集合） |
| $\mathbb{1}[\cdot]$ | 指示関数（条件が真なら1、偽なら0） |
| $c(w_{1:i})$ | 期待将来文法性（EFG）。接頭辞の後にLLMで続きをサンプルしたとき、完成系列が文法を満たす確率 |
| $S$ | これまでにサンプルした系列の集合 |
| $\tilde{c}_S(w_{1:i})$ | $S$ に基づくEFGの上界近似 |

### 目標分布とGCDの近似

文法を満たす系列にLLMの確率を比例配分した目標分布は次のとおりです。

$$
Q^{P,G}(w) = \frac{\mathbb{1}[w \in \mathcal{L}(G)] \, P(w)}{\sum_{w'} \mathbb{1}[w' \in \mathcal{L}(G)] \, P(w')}
$$

逐次サンプリングでは、この分布の各条件付き確率は $P(w_i \mid w_{1:i-1}) \, c(w_{1:i}) $ に比例します。GCDは $c(w_{1:i})$ を接頭辞が文法に属するかの指示関数 $\mathbb{1}[w_{1:i} \in \mathcal{L}_{\mathrm{prefix}}(G)]$ で置き換えます。これは「文法を満たす経路が1つでもあれば、その経路の確率は同じ」とみなすことに等しく、Example 2のような偏りの原因になります。

### ASApの再帰的な上界近似

ASApは、$S$ に含まれる系列の情報を使って $c$ を近似します。論文の定式化は次のとおりです。

$$
\tilde{c}_S(w_{1:i}) =
\begin{cases}
\mathbb{1}[w_{1:i} \in \mathcal{L}_{\mathrm{prefix}}(G)] & \text{$S$ に $w_{1:i}$ で始まる系列がない場合} \\
\displaystyle\sum_{w_{i+1}} P(w_{i+1} \mid w_{1:i}) \, \tilde{c}_S(w_{1:i+1}) & \text{それ以外の場合}
\end{cases}
$$

サンプリングには、この近似を用いた分布を使います。

$$
\tilde{Q}_S(w_i \mid w_{1:i-1}) = \frac{P(w_i \mid w_{1:i-1}) \, \tilde{c}_S(w_{1:i})}{\sum_{w'_i} P(w'_i \mid w_{1:i-1}) \, \tilde{c}_S(w_{1:i-1}, w'_i)}
$$

直感は次のとおりです。ある接頭辞の下でサンプルが一度も出ていなければ、GCDと同じく文法適合性だけを見ます。サンプルが既に存在する接頭辞では、実際に観測された続きの確率を使って「その先が行き止まりかどうか」を推定し直します。行き止まりの枝は次第に重みが下がり、文法を満たす枝の確率が相対的に上がります。

### 従来手法との比較

- **GCD（トークンマスキング）**: 文法適合性を各ステップで局所的に判定します。サンプルの履歴を使わないため、Example 2のような長期的な行き止まりを避けられません。
- **ASAp**: サンプルの履歴から行き止まりを学習します。論文は、サンプルが増えると近似が真の分布に近づくと述べています。
- **トレードオフ**: ASApは過去のサンプルを保持するため、メモリと計算量が増えます。また、収束には多くのサンプルが必要です。

## アルゴリズム

以下は上の式を説明するための簡略実装です。著者の実装ではありません。トークン列をそのまま接頭辞のタプルで扱い、完成した系列の判定とLLMの次トークン分布は外部から与えるものとしています。

```python
from __future__ import annotations

from typing import Callable

Token = int
Prefix = tuple[Token, ...]


class ASApEstimator:
    """ASApのEFG上界近似をサンプル履歴から計算する説明用クラス。

    Attributes:
        is_grammar_prefix: 接頭辞が文法の接頭辞言語に属するかを判定する関数。
        next_probs: 接頭辞に対するLLMの次トークン確率（非ゼロのもののみ）を返す関数。
        max_len: 系列の最大長。この長さに達した接頭辞を完成系列として扱う。
    """

    def __init__(
        self,
        is_grammar_prefix: Callable[[Prefix], bool],
        next_probs: Callable[[Prefix], dict[Token, float]],
        max_len: int,
    ) -> None:
        """推定器を初期化する。

        Args:
            is_grammar_prefix: 文法の接頭辞判定関数。
            next_probs: LLMの次トークン確率を返す関数。
            max_len: 系列の最大長。
        """
        self._is_grammar_prefix = is_grammar_prefix
        self._next_probs = next_probs
        self._max_len = max_len
        self._prefixes: set[Prefix] = {()}
        self._cache: dict[Prefix, float] = {}

    def add_sample(self, seq: Prefix) -> None:
        """サンプルした系列を履歴に追加し、キャッシュを破棄する。

        Args:
            seq: サンプルされた完成系列（トークン列）。
        """
        for i in range(len(seq) + 1):
            self._prefixes.add(seq[:i])
        self._cache.clear()

    def efg(self, prefix: Prefix) -> float:
        """接頭辞に対するEFGの上界近似 c~_S(prefix) を返す。

        サンプル履歴に現れない接頭辞は指示関数で近似する。
        現れる接頭辞は、次トークン確率で子の近似値を重み付き和にする。

        Args:
            prefix: 評価する接頭辞。

        Returns:
            0以上1以下の近似値。
        """
        if prefix in self._cache:
            return self._cache[prefix]
        if prefix not in self._prefixes or len(prefix) == self._max_len:
            value = float(self._is_grammar_prefix(prefix))
        else:
            value = sum(
                p * self.efg(prefix + (tok,))
                for tok, p in self._next_probs(prefix).items()
            )
        self._cache[prefix] = value
        return value

    def sampling_distribution(self, prefix: Prefix) -> dict[Token, float]:
        """ASApのサンプリング分布 Q~_S(. | prefix) を返す。

        Args:
            prefix: 現在の接頭辞。

        Returns:
            トークンから確率への写像。確率の総和は1になる。

        Raises:
            ValueError: 全トークンの重みが0になり正規化できない場合。
        """
        weights = {
            tok: p * self.efg(prefix + (tok,))
            for tok, p in self._next_probs(prefix).items()
        }
        total = sum(weights.values())
        if total <= 0.0:
            raise ValueError(f"no grammar-feasible continuation for prefix={prefix}")
        return {tok: w / total for tok, w in weights.items()}
```

この実装の計算量は、サンプル履歴の接頭辞の数と、各接頭辞での次トークン候補数に比例します。実運用では、次トークン分布の取得を一回にまとめ、log空間で計算して数値の桁落ちを防ぐ必要があります。また、`is_grammar_prefix` は毎回完全な構文解析をやり直すのではなく、増分パーサの状態を保持するほうが効率的です。

## 実装のポイント

- **次トークン分布の取得コスト**: ASApはLLMの全語彙の確率を必要とします。APIがlogitsや確率を返さない場合、この手法は適用できません。
- **接頭辞の木構造**: サンプル履歴は接頭辞の木として保持すると、検索とキャッシュが単純になります。
- **文法判定の増分化**: 接頭辞判定を毎回フルパースすると、長い出力で計算量が膨らみます。LR系やEarley系の増分パーサの状態を接頭辞と一緒に持つと扱いやすくなります。
- **数値安定性**: 確率の積は急速に小さくなるため、log確率で持ち、正規化時に最大値を引くのが基本です。
- **既存実装の利用**: 文法制約付きデコーディングの既存ライブラリ（後述の関連研究を参照）でGCDを先に導入し、分布の歪みが問題になった時点でASApを検討するという段階的な進め方が現実的です。

## Production Deployment Guide

この論文はJSON構造化出力の実装に関わるため、本番構成の検討メモを付けます。ただし、以下の数値はすべて概算の仮定に基づくもので、2026年12月時点のAWS ap-northeast-1の料金を本記事で確認したものではありません。実際の料金は各サービスの料金ページで確認してください。

### ASApの配置制約

ASApは次トークンの確率分布と、サンプルをまたいで持ち越す状態を必要とします。Amazon Bedrockなどのマネージドモデルは、通常このlogitsを返しません。したがって、マネージドAPIを使う構成では、ASApそのものは動かせません。その場合、プロバイダ側の構造化出力機能と、出力のスキーマ検証・分布の監視を組み合わせるのが現実的です。ASApを使うには、LLMを自前でホストする構成が必要です。

### 構成の比較

| 項目 | Small | Medium | Large |
|------|-------|--------|-------|
| 想定 | 社内ツール、月数万リクエスト | 業務システム、月数百万リクエスト | 自前モデルでASApを適用、高スループット |
| 推論 | マネージドAPI（構造化出力） | マネージドAPI＋検証 | EKS上のGPU推論（vLLM等） |
| 状態管理 | DynamoDB | DynamoDB | ElastiCache（Redis）またはプロセス内キャッシュ |
| 検証 | Lambda（スキーマ検証） | Lambda（スキーマ検証＋再試行） | 推論サーバ内でASApを適用 |
| ASAp適用 | 不可 | 不可 | 可 |

### Terraform（Small構成）

以下は、検証用Lambdaと状態保存用DynamoDBの最小構成です。

```hcl
resource "aws_dynamodb_table" "decode_state" {
  name         = "asap-decode-state"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "session_id"

  attribute {
    name = "session_id"
    type = "S"
  }

  ttl {
    attribute_name = "expires_at"
    enabled        = true
  }
}

resource "aws_iam_role" "validator" {
  name = "structured-output-validator"
  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
      Action    = "sts:AssumeRole"
    }]
  })
}

resource "aws_lambda_function" "validator" {
  function_name = "structured-output-validator"
  role          = aws_iam_role.validator.arn
  handler       = "app.handler"
  runtime       = "python3.12"
  filename      = "build/lambda.zip"
  timeout       = 30
  memory_size   = 1024

  environment {
    variables = {
      TABLE_NAME = aws_dynamodb_table.decode_state.name
    }
  }
}
```

Lambdaの実行ロールには、DynamoDBへのアクセス権限を別途付与してください。上記は構成例で、動作確認は行っていません。

### Karpenter（Large構成）

GPUノードはKarpenterのNodePoolで管理します。以下はv1 APIの例です。

```yaml
apiVersion: karpenter.sh/v1
kind: NodePool
metadata:
  name: gpu-inference
spec:
  template:
    spec:
      requirements:
        - key: karpenter.k8s.aws/instance-family
          operator: In
          values: ["g6"]
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["spot", "on-demand"]
      nodeClassRef:
        group: karpenter.k8s.aws
        kind: EC2NodeClass
        name: gpu
  limits:
    nvidia.com/gpu: 8
  disruption:
    consolidationPolicy: WhenEmptyOrUnderutilized
    consolidateAfter: 5m
```

Spot中断に備え、推論サーバは再接続可能なセッション状態を外部ストアに保存する設計にしてください。

### 運用・監視

- **CloudWatchカスタムメトリクス**: `asap/decode_latency_ms`（1リクエストの生成時間）、`asap/grammar_reject_rate`（文法違反で再試行された割合）、`asap/sample_store_size`（サンプル履歴の大きさ）を発行します。
- **アラーム**: 生成時間のp95と、文法違反率の急増を監視します。
- **X-Ray**: 推論呼び出し、検証、状態読み書きのトレースを残し、どの段階で遅延が出るかを特定します。
- **Cost Explorer**: リソースに `project` と `component` のタグを付け、構成ごとの費用を比較します。
- **ログ**: 構造化JSONで出力し、リクエストIDを全段階で引き継ぎます。プロンプトの本文はPIIを含む可能性があるため、ハッシュ化して記録します。

### コスト最適化チェックリスト

1. マネージドAPIの構造化出力で足りるかを最初に確認する
2. ASApが必要かは、GCDとの出力比較で判断する
3. 推論GPUはSpotを優先し、中断に耐える設計にする
4. Karpenterのconsolidationを有効にし、アイドルノードを縮退させる
5. GPUは用途に合う最小のインスタンスファミリーを選ぶ
6. バッチ処理可能なリクエストはまとめて送る
7. 系列の最大長を業務要件に合わせて制限する
8. サンプル履歴の保持期間をTTLで制限する
9. サンプル履歴の上限数を設定し、古いものから削除する
10. 接頭辞キャッシュのヒット率を監視する
11. 文法判定の増分化でCPU時間を抑える
12. 検証の再試行回数に上限を設ける
13. 再試行の間隔は指数バックオフとジッタを付ける
14. 同一プロンプトの結果はキャッシュ可能か検討する
15. プロンプトを短くできないか定期的に見直す
16. 不要なログの保存期間をS3のライフサイクルで短くする
17. DynamoDBはオンデマンドから、実測に基づきプロビジョンドへ移行を検討する
18. Lambdaのメモリ設定をプロファイルに基づいて調整する
19. NATゲートウェイの通信量を確認し、VPCエンドポイントで代替できるか検討する
20. 月次でCost Explorerのタグ別費用を確認する
21. 予算アラートを設定し、閾値超過時に通知する
22. モデルのバージョンを固定し、更新時は出力分布の変化を比較する

### 注意事項

本記事の構成と数値は検討用の仮定です。実際の本番導入では、負荷試験と料金の再確認が必要です。

## 実験結果

本記事で原文を確認できた数値は以下のとおりです。ベンチマーク別の正解数表（論文のTable 1）は、本記事の取得では確認できなかったため掲載しません。

| 指標 | 論文の報告 | 出典 |
|------|-----------|------|
| 1で終わる出力の割合（GCD） | 約30% | 論文 Example 3 |
| 1で終わる出力の割合（LLM単体） | 約90% | 論文 Example 2 |
| 正解数（幾何平均） | ASApはGCDより38%多い | 論文 Section 4（Results） |
| 正解数（両手法が解けるSLIA） | ASApはGCDより73%少ない | 論文 Section 4（Results） |

最後の行は、ASApが常に優れているわけではないことを示しています。著者らは、両手法が解けるベンチマークでは、ASApの正解数がGCDより少ないと報告しています。全体の傾向と、ベンチマークごとの差を区別して読む必要があります。

### 制約と限界

- **収束の速さ**: ASApの近似は、サンプル数が増えて初めて真の値に近づきます。サンプル数が少ない段階では、GCDと大きく変わらないこともあります。
- **対象の限定**: 論文は主に文法制約を扱っています。より一般的な制約（意味的な制約など）への拡張は、本記事の確認範囲では今後の課題とされています。
- **統計的な誤差**: 本記事で確認した範囲では、結果の信頼区間や複数シードでの分散は報告されていません。
- **実装コスト**: 次トークン分布と履歴の保持が必要で、マネージドAPIでは使えません。

## 実運用への応用

プロンプトエンジニアリングの実務では、まず以下の順で検討するのが現実的です。

1. マネージドAPIの構造化出力（JSON schema指定）で、文法適合性を確保する
2. 出力の意味的な品質に問題があれば、サンプル例や検証ステップを追加する
3. 自前ホストのモデルを使い、分布の歪みが品質に影響していると示せた場合に限り、ASApを検討する

ASApは、構造化出力の品質を理論的に改善する方向性を示しています。一方で、実運用では計算コストと実装の複雑さが増えるため、効果を測ってから導入するのが妥当です。

## 関連研究

- **Geng et al.（Grammar-constrained decoding, Transformers-CFG）**: 文法制約付きデコーディングの代表的な実装です。本論文の実験基盤もこの系統に基づきます。
- **Willard & Louf（Efficient guided generation）**: 正規表現やJSONスキーマに基づく効率的なガイド付き生成を扱います。
- **Scholak et al.（PICARD）**: 自己回帰デコーディング中に候補を検査し、無効な出力を除外する手法です。Text-to-SQLで用いられました。
- **Beurer-Kellner et al.（LMQL）**: 制約を含むプロンプト言語を提案しています。

## まとめと今後の展望

著者らは、文法制約付きデコーディングが、文法的には正しくてもLLMの分布から外れた出力を生むことを示しました。そのうえで、過去のサンプルを使って期待将来文法性を上界近似するASApを提案しています。

構造化出力の実務では、まずマネージドAPIの機能で文法適合性を確保することが第一歩です。分布の歪みが実際に品質問題になっているかを測定したうえで、自前ホストのモデルにASApを適用するかを判断するのが妥当です。今後は、より一般的な制約への拡張と、サンプル効率の改善が鍵になると考えられます。

## 参考文献

- Kanghee Park, Jiayu Wang, Taylor Berg-Kirkpatrick, Nadia Polikarpova, Loris D'Antoni. "Grammar-Aligned Decoding." arXiv:2405.21047, 2024. https://arxiv.org/abs/2405.21047
- Geng, S. et al. Grammar-Constrained Decoding（Transformers-CFG）.
- Willard, B. T. & Louf, R. "Efficient Guided Generation for Large Language Models." https://arxiv.org/abs/2307.09702
- Scholak, T. et al. "PICARD: Parsing Incrementally for Constrained Auto-Regressive Decoding from Language Models." EMNLP 2021.
- Beurer-Kellner, L. et al. "Prompting Is All You Need: LLM Programming with LMQL." https://arxiv.org/abs/2212.06094
