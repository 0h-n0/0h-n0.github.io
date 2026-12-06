---
layout: post
title: "LangGraphの障害耐性設計: RetryPolicy・TimeoutPolicy・error_handlerによるノード単位の耐障害メカニズム"
description: "LangChain公式ブログが解説するLangGraphのRetryPolicy・TimeoutPolicy・error_handlerの3プリミティブを詳解し、SAGAパターンによる補償トランザクション実装まで解説する"
categories: [blog, tech_blog]
tags: [langgraph, fault-tolerance, retry, timeout, error-handler, python, agent, statemachine, llm]
date: 2026-12-07 12:00:00 +0900
source_type: tech_blog
source_domain: langchain.com
source_url: https://www.langchain.com/blog/fault-tolerance-in-langgraph
zenn_article: 3b55cbbad2939e
zenn_url: https://zenn.dev/0h_n0/articles/3b55cbbad2939e
math: true
mermaid: true
target_audience: "修士学生レベル"
---

## ブログ概要（Summary）

本記事は [https://www.langchain.com/blog/fault-tolerance-in-langgraph](https://www.langchain.com/blog/fault-tolerance-in-langgraph) の解説記事です。

LangChain社が2026年6月4日に公開したこのブログでは、LangGraphにおける障害耐性（fault tolerance）を実現する3つのプリミティブ — **RetryPolicy**（指数バックオフ付き自動リトライ）、**TimeoutPolicy**（ウォールクロック・進捗ベースのタイムアウト）、**error_handler**（リトライ消耗後のエラーハンドリング）— の設計思想と実装方法が解説されている。ブログの著者であるQuanzheng Long氏とSydney Runkle氏は、「リトライやエラーハンドリングのボイラープレートがビジネスロジックを上回ることが多い」と指摘し、LangGraphがグラフ実行を制御しているからこそ宣言的な障害耐性が可能になると述べている。

この記事は [Zenn記事: LangGraph Subgraph合成で階層型ステートマシンを構築する実装パターン](https://zenn.dev/0h_n0/articles/3b55cbbad2939e) の深掘りです。

## 情報源

- **種別**: 企業テックブログ
- **URL**: [https://www.langchain.com/blog/fault-tolerance-in-langgraph](https://www.langchain.com/blog/fault-tolerance-in-langgraph)
- **組織**: LangChain Inc.
- **著者**: Quanzheng Long, Sydney Runkle
- **発表日**: 2026年6月4日

## 技術的背景（Technical Background）

LLMエージェントワークフローの本番運用では、外部APIの一時的障害、LLMプロバイダのレートリミット、ネットワークタイムアウトなど、**一時的（transient）な障害**が避けられない。従来のアプローチでは、各ノード内部に`try/except`ブロックとリトライロジックを手動実装する必要があった。この結果、以下の問題が生じていた。

1. **ボイラープレートの肥大化**: ブログでは「リトライとエラーハンドリングのボイラープレートがビジネスロジックを上回る」と指摘されている
2. **一貫性の欠如**: 各ノードで異なるリトライ戦略が混在し、ワークフロー全体の信頼性を保証できない
3. **復旧の困難さ**: チェックポイントとエラーハンドリングの整合性が手動管理になり、プロセスクラッシュ時の再開が不確実になる

LangGraphはグラフの実行エンジン自体がノードのライフサイクルを管理しているため、フレームワークレベルで宣言的な障害耐性プリミティブを提供できる。これは、ワークフローを「ただのPython関数呼び出し」ではなく「状態遷移を管理するグラフ構造」として扱うLangGraphの設計上の優位性である。

Zenn記事で解説されているサブグラフ合成とper-nodeタイムアウト・エラーハンドラは、このブログで詳述されている3つのプリミティブが基盤となっている。

## 3つの障害耐性プリミティブの詳細（Core Primitives）

LangChain社のブログでは、すべてのプリミティブが`add_node`のパラメータとしてノードに付与される設計を採用している。この「ノード単位の宣言的設定」が設計上の核心である。

### 1. RetryPolicy: 指数バックオフ付き自動リトライ

RetryPolicyは一時的な障害に対する自動リトライメカニズムである。ブログでは以下のパラメータが解説されている。

```python
from langgraph.types import RetryPolicy

retry_config = RetryPolicy(
    initial_interval=0.5,   # 初回リトライまでの待機時間（秒）
    backoff_factor=2.0,     # バックオフ係数（指数的増加）
    max_interval=128.0,     # リトライ間隔の上限（秒）
    max_attempts=3,         # 最大リトライ回数
    jitter=True,            # ジッタ付与（thundering herd回避）
    retry_on=(ConnectionError, TimeoutError),  # リトライ対象例外
)
```

**リトライ間隔の計算式**:

$$
t_n = \min\left(\text{initial\_interval} \times \text{backoff\_factor}^{n-1} + \epsilon, \text{max\_interval}\right)
$$

ここで、$n$はリトライ回数（1-indexed）、$\epsilon$は`jitter=True`時にランダムに付与される微小値（thundering herd problem回避のため）である。

たとえば`initial_interval=0.5`, `backoff_factor=2.0`の場合:
- 1回目のリトライ: 約0.5秒後
- 2回目のリトライ: 約1.0秒後
- 3回目のリトライ: 約2.0秒後

**retry_onの設計判断**:

ブログでは、`retry_on`のデフォルト動作について以下のように解説されている。

| リトライ対象（デフォルト） | リトライ非対象（デフォルト） |
|---|---|
| `ConnectionError` | `ValueError` |
| `httpx`/`requests`の5xxレスポンス | `TypeError` |
| その他の一時的カテゴリ | `RuntimeError` |

ブログの著者らは、`ValueError`・`TypeError`・`RuntimeError`を「ほぼ常にプログラミングバグ」と位置づけ、リトライしないことが正しい判断であると述べている。これにより、一時的障害とプログラムのバグが明確に分離される。

`retry_on`にはcallableも渡すことができ、実行時の例外の内容に基づいてリトライの要否を判定できる。

```python
def should_retry(error: Exception) -> bool:
    """カスタムリトライ判定ロジック"""
    if isinstance(error, ConnectionError):
        return True
    if hasattr(error, 'status_code') and error.status_code >= 500:
        return True
    return False

retry_config = RetryPolicy(
    max_attempts=3,
    retry_on=should_retry,
)
```

### 2. TimeoutPolicy: ウォールクロック・進捗ベースのタイムアウト

TimeoutPolicyは、ノードの実行時間を2つの軸で制限するメカニズムである。

```python
from langgraph.types import TimeoutPolicy

timeout_config = TimeoutPolicy(
    run_timeout=30.0,   # ウォールクロック上限（秒）
    idle_timeout=5.0,   # 進捗なし上限（秒）
    refresh_on="auto",  # 進捗シグナル検出モード
)
```

**2つのタイムアウト軸**:

```mermaid
graph LR
    A[ノード開始] --> B{run_timeout経過?}
    B -->|Yes| E[NodeTimeoutError]
    B -->|No| C{進捗シグナル検出?}
    C -->|Yes| D[idle_timerリセット]
    C -->|No| F{idle_timeout経過?}
    F -->|Yes| E
    F -->|No| C
    D --> B
```

- **run_timeout**: ノード1回の実行に対するハードなウォールクロック上限。LLMの応答が無限に続く場合などのセーフティネット
- **idle_timeout**: 最後の進捗シグナルからの経過時間上限。LLMがストリーミング中に「黙り込む」ケースを検知する

**進捗シグナル（refresh_on="auto"時）**:

ブログでは、以下の4種類のイベントが自動的にidle_timerをリセットする進捗シグナルとして認識されると解説されている。

1. **チャネル書き込み**: ノードが状態を更新した場合
2. **ストリームチャンク**: LangChainのLLMモデルからのストリーミング出力
3. **子タスクイベント**: サブグラフ内のノード実行イベント
4. **LangChainコールバック**: LangChainのコールバックシステム経由のイベント

`refresh_on="heartbeat"`モードでは、ノード内から明示的に`runtime.heartbeat()`を呼び出す必要がある。長時間のカスタム計算処理で、LangChainの標準的なイベントが発生しない場合に使用する。

タイムアウト発火時には`NodeTimeoutError`が送出される。これはRetryPolicyの対象となるため、タイムアウト→リトライ→再タイムアウトという連鎖が自然に実現される。

### 3. error_handler: リトライ消耗後のフォールバック

error_handlerは、RetryPolicyのリトライがすべて消耗した後に実行されるハンドラである。

```python
from langgraph.types import NodeError, Command

def handle_model_failure(state: dict, error: NodeError) -> dict:
    """LLM呼び出し失敗時のフォールバック処理"""
    failed_node = error.node    # 失敗したノード名
    original_error = error.error  # 元の例外オブジェクト
    return {"status": f"ノード {failed_node} が失敗: {original_error}"}

builder.add_node(
    "call_llm",
    call_llm_node,
    retry_policy=RetryPolicy(max_attempts=3),
    timeout=TimeoutPolicy(run_timeout=30.0),
    error_handler=handle_model_failure,
)
```

**error_handlerの実行モデル**:

ブログでは、error_handlerの実行モデルについて以下の重要な特性が解説されている。

1. **リトライ消耗後にのみ発火**: 個々の例外ごとではなく、RetryPolicyのmax_attemptsをすべて消費した後に1回だけ実行される
2. **チェックポイントとの統合**: 失敗したノードの`ERROR`書き込みがチェックポイントにコミットされた後、ハンドラが同一ステップの新しいタスクとしてスケジュールされる
3. **クラッシュ耐性**: プロセスがハンドラ実行中にクラッシュした場合、再開時にハンドラが再スケジュールされる（失敗したノードではなくハンドラが再実行される点が重要）
4. **並行実行との共存**: ハンドラは同一superstep内で並行実行中の他のノードと同時に実行され、互いに待機しない
5. **再帰防止**: ハンドラ自体にerror_handlerを設定することはできない（無限再帰を防止）

**error_handlerからCommandを返す**:

ブログでは、error_handlerが`Command`オブジェクトを返すことで、代替フローへの遷移が可能であると解説されている。

```python
from langgraph.types import Command

def route_to_fallback(state: dict, error: NodeError) -> Command:
    """失敗時に代替ノードへ遷移する"""
    return Command(
        update={"status": f"ノード {error.node} が失敗、フォールバックへ遷移"},
        goto="fallback_node",
    )
```

### set_node_defaults: デフォルト設定の一括適用

`set_node_defaults`を使うと、グラフ内の全ノードにデフォルトのポリシーを一括設定できる。ただし、個別ノードの設定が常に優先される。

```python
builder.set_node_defaults(
    retry_policy=RetryPolicy(max_attempts=2, backoff_factor=1.5),
    error_handler=default_error_handler,
)

# このノードはデフォルト設定を継承
builder.add_node("node_a", node_a_fn)

# このノードは個別設定が優先される
builder.add_node("node_b", node_b_fn,
    retry_policy=RetryPolicy(max_attempts=5),  # デフォルトを上書き
)
```

ブログでは、`set_node_defaults`の設定は各グラフが独立して管理し、**親グラフの設定はサブグラフに自動伝播しない**と述べられている。サブグラフには独自の`set_node_defaults`を設定する必要がある。

## SAGAパターンによる補償トランザクション（Architecture）

ブログでは、3つのプリミティブを組み合わせた実践的なパターンとして、**SAGAパターン**によるフライト予約ワークフローが紹介されている。SAGAパターンは分散トランザクションにおいて、各ステップが失敗した場合に前のステップの補償操作（undo）を実行する設計パターンである。

```mermaid
graph TD
    A[座席予約] -->|成功| B[決済処理]
    B -->|成功| C[チケット発行]
    C -->|成功| D[完了]
    A -->|失敗| E[補償処理]
    B -->|失敗| E
    C -->|失敗| E
    E --> F[座席予約取消]
    F --> G[決済返金]
    G --> H[処理中断]
```

```python
from typing import Annotated
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END
from langgraph.types import RetryPolicy, Command, NodeError
from operator import add

class BookingState(TypedDict):
    booking_id: str
    status: str
    logs: Annotated[list[str], add]

RETRYABLE = RetryPolicy(
    max_attempts=3,
    backoff_factor=2.0,
    jitter=True,
    retry_on=(ConnectionError, TimeoutError),
)

def reserve_seat(state: BookingState) -> dict:
    """座席予約API呼び出し"""
    return {"logs": [f"座席予約完了: {state['booking_id']}"]}

def process_payment(state: BookingState) -> dict:
    """決済処理API呼び出し"""
    return {"logs": ["決済処理完了"]}

def issue_ticket(state: BookingState) -> dict:
    """チケット発行API呼び出し"""
    return {"logs": ["チケット発行完了"], "status": "confirmed"}

def to_compensate(state: BookingState, error: NodeError) -> Command:
    """リトライ消耗後、補償処理へ遷移する"""
    return Command(
        update={"logs": [f"FAILED:{error.node}"], "status": "compensating"},
        goto="compensate",
    )

def compensate(state: BookingState) -> dict:
    """補償処理: 予約済みリソースを順にロールバック"""
    rollback_log = []
    for log_entry in state["logs"]:
        if "座席予約完了" in log_entry:
            rollback_log.append("座席予約を取消")
        if "決済処理完了" in log_entry:
            rollback_log.append("決済を返金処理")
    return {"logs": rollback_log, "status": "rolled_back"}

builder = StateGraph(BookingState)
builder.set_node_defaults(
    retry_policy=RETRYABLE,
    error_handler=to_compensate,
)
builder.add_node("reserve_seat", reserve_seat)
builder.add_node("process_payment", process_payment)
builder.add_node("issue_ticket", issue_ticket)
builder.add_node("compensate", compensate)

builder.add_edge(START, "reserve_seat")
builder.add_edge("reserve_seat", "process_payment")
builder.add_edge("process_payment", "issue_ticket")
builder.add_edge("issue_ticket", END)
builder.add_edge("compensate", END)
```

このパターンのポイントは以下の通りである。

1. **set_node_defaultsで一括設定**: 全ノードにリトライポリシーとエラーハンドラを一括適用
2. **Commandでフロー制御**: error_handlerがCommandを返すことで、通常フローから補償フローへの遷移を宣言的に記述
3. **チェックポイントによる復旧**: 各ノードの実行結果がチェックポイントに記録されるため、プロセスクラッシュ後も状態が保持される

## サブグラフとの統合パターン

Zenn記事で解説されているサブグラフ合成パターンと、本ブログの障害耐性プリミティブは相互補完的である。サブグラフをノードとして親グラフに追加する際、同じretry_policy・error_handlerを設定できる。

```python
from langgraph.types import RetryPolicy

# payment_subgraphはcompile()済みのサブグラフ
parent_builder.add_node(
    "payment_flow",
    payment_subgraph,
    retry_policy=RetryPolicy(max_attempts=3, backoff_factor=2.0),
    error_handler=handle_payment_failure,
)
```

この設計により、**サブグラフ全体を1つの障害単位として扱う**ことが可能になる。サブグラフ内部のどのノードで例外が発生しても、未処理のまま親グラフに伝播した例外はRetryPolicyの対象となり、リトライ消耗後にerror_handlerが発火する。

ただし、前述の通り`set_node_defaults`は親からサブグラフに伝播しない。サブグラフ内部のノードにも障害耐性を設定したい場合は、サブグラフ側で独立して`set_node_defaults`を呼び出す必要がある。

## パフォーマンス最適化（Performance）

ブログの3プリミティブを適用する際のパフォーマンスに関する考慮事項を整理する。

**リトライのレイテンシ影響**:

指数バックオフの合計待機時間は以下の式で概算できる。

$$
T_{\text{total}} = \sum_{n=1}^{N-1} \min\left(t_0 \cdot r^{n-1}, t_{\max}\right)
$$

ここで$t_0$はinitial_interval、$r$はbackoff_factor、$t_{\max}$はmax_interval、$N$はmax_attemptsである。

たとえば`initial_interval=0.5, backoff_factor=2.0, max_attempts=4`の場合:
- 合計最大待機時間: $0.5 + 1.0 + 2.0 = 3.5$秒（ジッタ除く）
- エンドユーザーへの応答遅延: 元のノード実行時間 + 3.5秒 × リトライ回数

**タイムアウトの設定指針**:

| パラメータ | LLM呼び出しノード | 外部API呼び出しノード | 計算ノード |
|---|---|---|---|
| run_timeout | 60-120秒 | 10-30秒 | 用途依存 |
| idle_timeout | 10-15秒 | 5秒 | 不使用 |
| refresh_on | auto | auto | heartbeat |

## 運用での学び（Production Lessons）

ブログの内容を本番運用の視点から整理すると、以下の設計判断が重要である。

**1. リトライ対象の適切な分類**:
- 一時的障害（ネットワーク、レートリミット）: リトライ対象
- プログラムバグ（ValueError等）: リトライ非対象
- LLMの出力品質問題（ハルシネーション等）: リトライ非対象（別の仕組みで対処）

**2. チェックポイントとerror_handlerの統合**:
ブログでは、error_handlerがチェックポイントに統合されている点が強調されている。失敗したノードのERROR状態がチェックポイントにコミットされてからハンドラが実行されるため、プロセスクラッシュ後の再開時にも一貫した状態が保証される。

**3. ハンドラの冪等性**:
error_handlerはプロセスクラッシュ後に再スケジュールされる可能性があるため、ハンドラ内のロジックは冪等（idempotent）に設計する必要がある。外部APIの呼び出しやデータベースへの書き込みを行う場合は、重複実行を考慮した設計が求められる。

## 学術研究との関連（Academic Connection）

LangGraphの障害耐性メカニズムは、分散システムの研究で確立されたパターンに基づいている。

- **指数バックオフ**: Ethernet MACプロトコルのBinary Exponential Backoffに起源を持つ（Metcalfe & Boggs, 1976）。クラウドサービスのリトライ戦略として広く採用されている
- **SAGAパターン**: Garcia-Molina & Salem (1987) が提案した長時間トランザクションの管理手法。マイクロサービスアーキテクチャでの分散トランザクション管理に応用されている
- **チェックポイント/リスタート**: 高性能計算（HPC）の分野で長時間実行ジョブの耐障害性として確立された手法

LangGraphのイノベーションは、これらの確立されたパターンを**LLMエージェントワークフローのグラフ構造に適合させた**点にある。ノード単位の宣言的設定により、分散システムの知見を持たない開発者でも適切な障害耐性を組み込める。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

LangGraphの障害耐性機能を活用したエージェントワークフローをAWSにデプロイする際の推奨構成を以下に示す。

**トラフィック量別の推奨構成**:

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト | 主要サービス |
|------|--------------|---------|-----------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $50-150 | Lambda + Bedrock + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $300-800 | Lambda + ECS Fargate + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $2,000-5,000 | EKS + Karpenter + EC2 Spot |

**Small構成の詳細** (月額$50-150):
- **Lambda**: 1GB RAM, 120秒タイムアウト ($25/月) — RetryPolicyの待機時間を考慮し長めに設定
- **Bedrock**: Claude 3.5 Haiku, Prompt Caching有効 ($80/月)
- **DynamoDB**: On-Demand、チェックポイント永続化用 ($10/月)
- **CloudWatch**: RetryPolicy・TimeoutPolicy監視 ($5/月)
- **API Gateway**: REST API ($5/月)

**Medium構成の詳細** (月額$300-800):
- **Lambda**: イベントトリガー ($50/月)
- **ECS Fargate**: 0.5 vCPU, 1GB RAM × 2タスク ($120/月) — 長時間ワークフロー実行
- **Bedrock**: Claude 3.5 Sonnet ($400/月)
- **ElastiCache Redis**: チェックポイントキャッシュ ($15/月)
- **ALB**: ロードバランサ ($20/月)

**Large構成の詳細** (月額$2,000-5,000):
- **EKS**: コントロールプレーン ($72/月)
- **EC2 Spot**: g5.xlarge × 2-4台 ($800/月)
- **Karpenter**: 自動スケーリング（追加コストなし）
- **Bedrock Batch**: 50%割引活用 ($2,000/月)
- **S3**: チェックポイントストレージ ($20/月)
- **CloudWatch + X-Ray**: 障害耐性メトリクス詳細監視 ($100/月)

**コスト削減テクニック**:
- Spot Instances使用で最大90%削減（EKS + Karpenter）
- Reserved Instances購入で最大72%削減（1年コミット）
- Bedrock Batch API使用で50%削減
- Prompt Caching有効化で30-90%削減
- Lambda: RetryPolicyの合計待機時間分のアイドルコストに注意

**コスト試算の注意事項**:
- 上記は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値です
- 実際のコストはトラフィックパターン、リージョン、バースト使用量により変動します
- 最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認してください

### Terraformインフラコード

**Small構成 (Serverless): Lambda + Bedrock + DynamoDB**

```hcl
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "langgraph-ft-vpc"
  cidr = "10.0.0.0/16"
  azs  = ["ap-northeast-1a", "ap-northeast-1c"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]

  enable_nat_gateway   = false
  enable_dns_hostnames = true
}

resource "aws_iam_role" "lambda_bedrock" {
  name = "langgraph-ft-lambda-role"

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

resource "aws_lambda_function" "langgraph_handler" {
  filename      = "lambda.zip"
  function_name = "langgraph-ft-handler"
  role          = aws_iam_role.lambda_bedrock.arn
  handler       = "index.handler"
  runtime       = "python3.12"
  timeout       = 120
  memory_size   = 1024

  environment {
    variables = {
      BEDROCK_MODEL_ID     = "anthropic.claude-3-5-haiku-20241022-v1:0"
      DYNAMODB_TABLE       = aws_dynamodb_table.checkpoint.name
      RETRY_MAX_ATTEMPTS   = "3"
      TIMEOUT_RUN_SECONDS  = "30"
      TIMEOUT_IDLE_SECONDS = "5"
    }
  }
}

resource "aws_dynamodb_table" "checkpoint" {
  name         = "langgraph-checkpoints"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "thread_id"
  range_key    = "checkpoint_ns"

  attribute {
    name = "thread_id"
    type = "S"
  }

  attribute {
    name = "checkpoint_ns"
    type = "S"
  }

  ttl {
    attribute_name = "expire_at"
    enabled        = true
  }
}

resource "aws_cloudwatch_metric_alarm" "retry_spike" {
  alarm_name          = "langgraph-retry-spike"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "RetryCount"
  namespace           = "LangGraph/FaultTolerance"
  period              = 3600
  statistic           = "Sum"
  threshold           = 50
  alarm_description   = "1時間あたりのリトライ回数が閾値超過"

  dimensions = {
    FunctionName = aws_lambda_function.langgraph_handler.function_name
  }
}
```

**Large構成 (Container): EKS + Karpenter + Spot Instances**

```hcl
module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.0"

  cluster_name    = "langgraph-ft-cluster"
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
      name: langgraph-spot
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

resource "aws_budgets_budget" "langgraph_monthly" {
  name         = "langgraph-ft-monthly"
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

1. **ネットワークセキュリティ**: EKSは`cluster_endpoint_public_access = false`に設定（VPN/Direct Connect経由）、Lambda: VPC内配置
2. **認証・認可**: IAMロール最小権限、MFA必須、IRSA（IAM Roles for Service Accounts）
3. **シークレット管理**: AWS Secrets Manager使用、環境変数ハードコード禁止、90日ごとのローテーション
4. **監査**: CloudTrail全リージョン有効化、Config有効化、GuardDuty有効化
5. **データ保護**: TLS 1.2以上必須、S3/DynamoDB/EBS全てKMS暗号化

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:

```sql
-- リトライ発生状況の可視化
fields @timestamp, node_name, retry_attempt, error_type
| filter retry_attempt > 0
| stats count(*) as retry_count by node_name, error_type, bin(1h)
| sort retry_count desc

-- タイムアウト発生レイテンシ分析
fields @timestamp, node_name, duration_ms, timeout_type
| filter timeout_type IN ["run_timeout", "idle_timeout"]
| stats pct(duration_ms, 95) as p95, pct(duration_ms, 99) as p99 by node_name, bin(5m)
```

**CloudWatch アラーム設定**:

```python
import boto3

cloudwatch = boto3.client('cloudwatch')

cloudwatch.put_metric_alarm(
    AlarmName='langgraph-error-handler-invocations',
    ComparisonOperator='GreaterThanThreshold',
    EvaluationPeriods=1,
    MetricName='ErrorHandlerInvocations',
    Namespace='LangGraph/FaultTolerance',
    Period=3600,
    Statistic='Sum',
    Threshold=10,
    ActionsEnabled=True,
    AlarmActions=['arn:aws:sns:ap-northeast-1:123456789:langgraph-alerts'],
    AlarmDescription='error_handler発火回数が閾値超過（リトライ消耗頻度増加）'
)

cloudwatch.put_metric_alarm(
    AlarmName='langgraph-timeout-spike',
    ComparisonOperator='GreaterThanThreshold',
    EvaluationPeriods=2,
    MetricName='NodeTimeoutError',
    Namespace='LangGraph/FaultTolerance',
    Period=300,
    Statistic='Sum',
    Threshold=5,
    AlarmDescription='5分あたりのNodeTimeoutError数が閾値超過'
)
```

**X-Ray トレーシング設定**:

```python
from aws_xray_sdk.core import xray_recorder
from aws_xray_sdk.core import patch_all

patch_all()

@xray_recorder.capture('langgraph_node_execution')
def execute_with_tracing(node_name: str, state: dict):
    xray_recorder.put_annotation('node_name', node_name)
    xray_recorder.put_annotation('has_retry_policy', True)
    xray_recorder.put_metadata('state_keys', list(state.keys()))

    try:
        result = execute_node(node_name, state)
        xray_recorder.put_annotation('status', 'success')
        return result
    except Exception as e:
        xray_recorder.put_annotation('status', 'retry_or_error')
        xray_recorder.put_metadata('error_type', type(e).__name__)
        raise
```

### コスト最適化チェックリスト

**アーキテクチャ選択**:
- [ ] ~100 req/日 → Lambda + Bedrock (Serverless) - $50-150/月
- [ ] ~1000 req/日 → ECS Fargate + Bedrock (Hybrid) - $300-800/月
- [ ] 10000+ req/日 → EKS + Spot Instances (Container) - $2,000-5,000/月

**リソース最適化**:
- [ ] EC2: Spot Instances優先（最大90%削減、Karpenter自動管理）
- [ ] Reserved Instances: 1年コミットで72%削減
- [ ] Savings Plans: Compute Savings Plans検討
- [ ] Lambda: RetryPolicyの待機時間を考慮したタイムアウト設定（リトライ中のアイドルコスト最小化）
- [ ] ECS/EKS: アイドルタイムのスケールダウン

**LLMコスト削減**:
- [ ] Bedrock Batch API: 50%割引（非リアルタイム処理）
- [ ] Prompt Caching: 30-90%削減
- [ ] モデル選択ロジック: error_handlerでフォールバック時に安価モデルへ切替
- [ ] トークン数制限: max_tokens設定

**監視・アラート**:
- [ ] AWS Budgets: 月額予算設定（80%警告、100%アラート）
- [ ] CloudWatch: リトライ回数・タイムアウト頻度の監視
- [ ] Cost Anomaly Detection: 自動異常検知
- [ ] 日次コストレポート: SNS/Slack自動送信

**リソース管理**:
- [ ] 未使用リソース削除: Lambda Insights, Trusted Advisor活用
- [ ] タグ戦略: 環境別（dev/staging/prod）でコスト可視化
- [ ] ライフサイクルポリシー: DynamoDBチェックポイントTTL設定
- [ ] 開発環境: 夜間停止（ECS/EKS Auto Scaling to Zero）

## まとめと実践への示唆

LangChain社のブログで解説されている3つの障害耐性プリミティブは、LLMエージェントワークフローの本番運用における信頼性を宣言的に向上させる設計を提供している。RetryPolicyによる一時的障害の自動回復、TimeoutPolicyによるハングの検知と制限、error_handlerによるリトライ消耗後のフォールバックを組み合わせることで、SAGAパターンのような複雑な補償トランザクションも実現できる。

Zenn記事で解説されているサブグラフ合成パターンと組み合わせる際は、(1) サブグラフ全体にretry_policyとerror_handlerを設定することでサブグラフ単位の障害分離が実現でき、(2) set_node_defaultsは親からサブグラフに伝播しないため独立して設定が必要である点に注意が求められる。

## 参考文献

- **Blog URL**: [https://www.langchain.com/blog/fault-tolerance-in-langgraph](https://www.langchain.com/blog/fault-tolerance-in-langgraph)
- **LangGraph公式ドキュメント: Fault Tolerance**: [https://docs.langchain.com/oss/python/langgraph/fault-tolerance](https://docs.langchain.com/oss/python/langgraph/fault-tolerance)
- **Related Zenn article**: [https://zenn.dev/0h_n0/articles/3b55cbbad2939e](https://zenn.dev/0h_n0/articles/3b55cbbad2939e)

---

:::message
この記事はAI（Claude Code）により自動生成されました。内容の正確性については情報源に基づいて検証していますが、最新の情報は公式ドキュメントもご確認ください。
:::
