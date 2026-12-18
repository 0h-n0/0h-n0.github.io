---
layout: post
title: "LlamaIndex Retrieval Harness解説: AIエージェントのためのファイルシステム型検索プリミティブ"
description: "Hybrid Retrieve・List Files・File Read・File Grepの4ツールでマルチステップ文書探索を実現するRetrieval Harnessの設計思想"
categories: [blog, tech_blog]
tags: [LlamaIndex, retrieval-harness, agentic-RAG, LlamaParse, tool-use]
date: 2026-12-19 10:40:00 +0900
source_type: tech_blog
source_domain: llamaindex.ai
source_url: https://www.llamaindex.ai/blog/announcing-retrieval-harness
zenn_article: 1813954f2c02ca
zenn_url: https://zenn.dev/0h_n0/articles/1813954f2c02ca
math: true
mermaid: true
target_audience: "修士学生レベル"
---

本記事は [https://www.llamaindex.ai/blog/announcing-retrieval-harness](https://www.llamaindex.ai/blog/announcing-retrieval-harness) の解説記事です。

## ブログ概要（Summary）

2026年6月29日、LlamaIndexチームはLlamaParse IndexにRetrieval Harnessを追加したことを公式ブログで発表した。Retrieval Harnessは、AIエージェントに対してファイルシステムレベルの4つのツール——Hybrid Retrieve（ハイブリッド検索）、List Files（ファイル一覧）、File Read（ファイル読み取り）、File Grep（正規表現検索）——を提供し、従来の単発ベクトル検索から**マルチステップ探索ループ**への転換を促すものである。ベータ版として有料ティアで提供が開始されている。

なお、本記事はLlamaIndex社の自社公式ブログの解説であり、第三者による独立したベンチマーク検証は本稿執筆時点では確認されていない。性能に関する主張はLlamaIndex社によるものである点に留意されたい。

この記事は [Zenn記事: LlamaParse v2×Retrieval Harnessで構築するドキュメントRAG実践ガイド](https://zenn.dev/0h_n0/articles/1813954f2c02ca) の深掘りです。

## 情報源

- **種別**: 企業テックブログ（LlamaIndex公式）
- **URL**: [https://www.llamaindex.ai/blog/announcing-retrieval-harness](https://www.llamaindex.ai/blog/announcing-retrieval-harness)
- **組織**: LlamaIndex（旧GPT Index）
- **発表日**: 2026年6月29日
- **関連リソース**:
  - [legal-kbリファレンスアプリ](https://www.marktechpost.com/2026/07/05/llamaindex-legal-kb-agentic-retrieval-over-index-v2-with-retrieve-find-read-and-grep-tools/)（2026年7月5日公開）
  - [Is Grep All You Need? Lexical vs Semantic Search for Agents](https://www.llamaindex.ai/blog/is-grep-all-you-need-lexical-vs-sematic-search-for-agents)（LlamaIndex公式ブログ）
  - Sen et al., "Is Grep All You Need? How Agent Harnesses Reshape Agentic Search" ([arXiv:2605.15184](https://arxiv.org/abs/2605.15184))

## 技術的背景（Technical Background）

### 従来RAGの限界

LlamaIndexは元々、チャンキング・Embedding生成・インデックス構築・検索という基本的なRAGプリミティブを提供するオープンソースプロジェクトとして始まった。このワークフローは単純なQAタスクでは十分に機能するが、エンタープライズ向けのエージェントシステムにはいくつかの構造的な限界がある。

**単発ベクトル検索（Single-shot Retrieval）の問題点**：

1. **チャンク境界問題**: ベクトル検索は事前に分割されたチャンク単位で結果を返す。表が分割されたり、文の途中で切れたりすると、取得されたチャンクだけでは文脈が不十分になる
2. **完全一致の弱さ**: Embeddingベースの類似度検索は意味的な類似性を捉えるが、型番・エラーコード・固有名詞などの完全一致検索には不向きである
3. **構造的探索の欠如**: 文書群のディレクトリ構造やファイル名に基づく絞り込みができない

LlamaIndexの公式ブログでは、エージェントがファイルを1つずつ総当たりで読み取るアプローチについて「トークン予算とレイテンシ制約を完全に破壊する」と述べている。

### Agentic RAGの台頭

2025年以降、単発検索から**エージェントが能動的にツールを呼び出すマルチステップ検索**への移行が加速している。Singh et al.のサーベイ論文（[arXiv:2501.09136](https://arxiv.org/abs/2501.09136)）では、Agentic RAGを「自律型エージェントをRAGパイプラインに組み込むシステム」と定義し、計画・ツール使用・振り返りの能力を備えることで、単発検索では対応できない複合質問に回答できるとしている。

Retrieval Harnessは、このAgentic RAGの流れを**ファイルシステム操作のアナロジー**で具現化した設計といえる。

## 実装アーキテクチャ（Architecture）

### Retrieval Harnessの4つのツール

Retrieval Harnessは、エージェントに以下の4つのツールをAPI経由で提供する。これらはLlamaParse Index v2のマネージドインフラストラクチャ上で動作する。

#### 1. Hybrid Retrieve（ハイブリッド検索）

**役割**: 高リコールな初回検索パス

ベクトル類似度検索とキーワード検索（BM25）を組み合わせ、さらに組み込みリランキングを適用する。エージェントの探索における最初のステップとして、関連するチャンク群を広くカバーする。

$$
\text{Score}_{\text{hybrid}}(q, d) = \alpha \cdot \text{sim}_{\text{vector}}(q, d) + (1 - \alpha) \cdot \text{BM25}(q, d)
$$

ここで、$q$はクエリ、$d$はドキュメントチャンク、$\alpha$はベクトル検索とBM25の重み付け係数（$0 \leq \alpha \leq 1$）である。

**特徴**:
- セマンティック検索が捉える概念的類似性と、BM25が捉えるキーワード完全一致の両方を活用
- リランキング後のtop-kチャンクをエージェントに返却
- George He氏（LlamaIndex Head of Engineering）は、Hybrid Retrieveでキーワード検索とセマンティック検索の結果を融合した後、上位100件にリランキングを適用する方式を紹介している

#### 2. List Files（ファイル一覧）

**役割**: インデックス内のドキュメント構造を把握

エージェントがインデックスに登録されたファイル一覧を取得し、ファイル名やメタデータで絞り込む。特定カテゴリのドキュメントを探索する際に利用する。

**ユースケース**:
- 「直近1ヶ月にアップロードされた契約書の一覧」
- 「特定プロジェクトに関連するドキュメントの特定」
- エージェントが検索対象を絞り込む前の「地図作成」ステップ

#### 3. File Grep（サーバーサイド正規表現検索）

**役割**: 指定ファイル内の正規表現パターンマッチ

特定のファイルに対してサーバーサイドで正規表現を実行し、マッチする行を返す。型番・エラーコード・特定のフレーズなど、**完全一致が必要な検索**に適する。

**特徴**:
- 正規表現はパースされたテキストに対して実行される（生のPDFバイナリではない）
- エージェントが無関係なチャンクを読み込む必要がないため、トークン消費を抑制
- ベクトル検索では「意味的に近いが厳密には異なる」結果が返されるケースを回避

```python
# Retrieval Harnessのgrep_fileツールの概念的な使い方
# エージェントが特定ファイル内のエラーコードを検索する例
result = agent.call_tool(
    "grep_file",
    pattern=r"ERR-\d{4}",  # 正規表現パターン
    file_id="contract_2026_q3.pdf"
)
# → マッチした行番号とテキストが返される
```

#### 4. File Read（ファイル読み取り）

**役割**: チャンク分断の解消

検索で返されたチャンクの前後の文脈が必要な場合、指定ファイルの全文または指定範囲を直接読み取る。表やコードブロックがチャンク境界で分断された場合に有効である。

**ユースケース**:
- 表の見出し行と数値行が別チャンクに分割されたケースの補完
- 長い数式の導出過程をまとめて取得
- 参考文献リストの全体取得

### マルチステップ探索ワークフロー

4つのツールは独立ではなく、エージェントが**段階的に組み合わせて使用**することを前提としている。典型的なワークフローを以下に示す。

```mermaid
sequenceDiagram
    participant U as ユーザー
    participant A as AIエージェント
    participant RH as Retrieval Harness
    participant Idx as LlamaParse Index

    U->>A: 質問を入力
    A->>RH: 1. Hybrid Retrieve(query)
    RH->>Idx: ベクトル + BM25 + リランク
    Idx-->>RH: 上位チャンク群
    RH-->>A: 検索結果

    A->>A: 情報が不十分と判断

    A->>RH: 2. List Files(keyword)
    RH->>Idx: ファイル名・メタデータフィルタ
    Idx-->>RH: ファイル一覧
    RH-->>A: 関連ファイル特定

    A->>RH: 3. File Grep(pattern, file_id)
    RH->>Idx: サーバーサイド正規表現
    Idx-->>RH: マッチ行
    RH-->>A: 正確な値を確認

    A->>RH: 4. File Read(file_id, range)
    RH->>Idx: 範囲指定読み取り
    Idx-->>RH: 周辺コンテキスト
    RH-->>A: 完全な文脈を取得

    A->>U: 回答生成（出典付き）
```

**重要な設計判断**: エージェントがすべてのツールを毎回呼び出す必要はない。Hybrid Retrieveだけで十分な場合はそこで回答を生成し、不足がある場合にのみFile GrepやFile Readに進む。LlamaIndexのブログでは、この段階的アプローチを「ファイルシステム操作のアナロジー」と表現している。

### LlamaParse Indexとの統合

Retrieval Harnessは、LlamaParse Index v2の一部として以下の機能と統合されている。

| 機能 | 説明 |
|------|------|
| **Retrieval Harness** | 4つのファイルシステム型ツール（前述） |
| **Visual Layout Preservation** | パース時にページスクリーンショットをキャプチャし、チャンクと紐付け。金融レポートの表やフォームなど、テキストだけでは不十分な場面で利用 |
| **Incremental Sync** | 変更されたファイルのみ処理。公式ブログの例では、1,000件のフォルダに50件追加された場合、50件のみがパイプラインを通過 |
| **Pipeline Observability** | 各ステージの処理状況とファイル数を可視化。取り込み失敗なのかワークフロー障害なのかを判別可能 |

## legal-kbリファレンスアプリ

2026年7月5日、LlamaIndexはRetrieval Harnessの設計思想を具体化した**legal-kb**リファレンスアプリを公開した。これはライブラリではなく、動作するWebアプリケーションとして提供されている。

### アーキテクチャ

各プロジェクトがLlamaParse Index v2のマネージドインデックスにマッピングされ、エージェントは以下の4つのツールを通じてインデックスにアクセスする：

| ツール名 | LlamaParse Index API | 機能 |
|---------|---------------------|------|
| `retrieve` | Hybrid Retrieve API | ハイブリッド検索（セマンティック + BM25 + リランキング） |
| `findFiles` | List Files API | ファイル名・メタデータによる絞り込み |
| `readFile` | File Read API | 指定ファイルの範囲読み取り |
| `grepFile` | File Grep API | サーバーサイド正規表現マッチ |

AlphaSignalの報道によると、公開時点でのlegal-kbのコミット数は18件であり、リファレンス実装としての位置づけが強いとされている。ライセンスは公開当初TBDであった。

### ローカル再現パターンとの対応

Zenn記事では、Retrieval Harnessの設計思想をローカルのLlamaIndexで再現するパターンが紹介されている。以下に、クラウド版とローカル再現版の対応を示す。

| Retrieval Harness（クラウド） | ローカル再現（Zenn記事） | 実装差異 |
|------------------------------|------------------------|---------|
| Hybrid Retrieve | `VectorStoreIndex.as_retriever()` | ローカル版はベクトル検索のみ（BM25なし） |
| List Files | `find_files()` FunctionTool | ローカル版はPythonのdict.keys()で代替 |
| File Read | `read_file()` FunctionTool | ローカル版はメモリ上のドキュメント全文から範囲抽出 |
| File Grep | `grep_file()` FunctionTool | ローカル版は`re.search()`で行単位マッチ |

**スケーラビリティの差異**: ローカル再現版はドキュメント全文をメモリに保持するため、大規模コーパス（100件以上）には適さない。クラウド版のRetrieval Harnessは、マネージドインフラストラクチャ上でサーバーサイド実行されるため、この制約がない。

## Grep vs. Embeddings論争

Retrieval Harnessの設計を理解する上で重要な背景が、2025年後半から2026年にかけて活発化した「Grep vs. Embeddings」論争である。

### 論争の概要

LlamaIndexのGeorge He氏（Head of Engineering）は、公式ブログ記事「Is Grep All You Need?」で以下の主張を展開している：

- **Grepが優位なケース**: コードベース検索、エラーコード検索、設定ファイル内の特定キーの検索など、パターンが明確な場合
- **Embeddingsが優位なケース**: 自然言語のQA、概念的に類似した文書の発見、言い換え表現への対応
- **結論**: 二項対立ではなく、コーパスの規模と性質に応じてハイブリッドアプローチが最適

Sen et al.の研究（[arXiv:2605.15184](https://arxiv.org/abs/2605.15184)、PwC所属の著者を含む）では、「検索アルゴリズムの選択よりも、ハーネス（ツール群）の設計がエージェントの検索性能により大きく影響する」という知見を報告している。これはRetrieval Harnessの設計理念——個々のツールの性能よりもツールの組み合わせ方が重要——と整合する。

### LlamaIndexの実験

LlamaIndexの別のブログ記事「Did Filesystem Tools Kill Vector Search?」では、ファイルシステム型エージェントと従来のRAGを比較した実験が報告されている。結果として：

- **正確性・関連性**: ファイルシステムエージェントが優位
- **速度**: 従来のRAG（単発検索）が優位
- **結論**: 「It depends（状況による）」

この結果は、Retrieval Harnessが単発検索を置き換えるのではなく、**補完する**設計であることを示唆している。

## パフォーマンス最適化（Performance）

### トークン効率の設計

Retrieval Harnessの設計における中心的な最適化目標は**トークン効率**である。

| アプローチ | トークン消費 | 精度 | レイテンシ |
|-----------|------------|------|-----------|
| 全ファイル読み取り | 極大（ファイル数 × 平均ファイルサイズ） | 高（見落としなし） | 極大 |
| 単発ベクトル検索 | 小（top-k × チャンクサイズ） | 中（チャンク境界問題） | 小 |
| Retrieval Harness | 中（段階的に必要分のみ） | 高（マルチステップ補完） | 中 |

**定量的なベンチマーク数値は、公式ブログおよび本稿執筆時点の公開資料には含まれていない。** 上記の比較は設計思想に基づく定性的な分析である。

### エージェントループの制御

マルチステップ検索ではエージェントがツールを何度も呼び出す可能性があり、無限ループのリスクがある。Zenn記事でも言及されているように、`max_function_calls`パラメータでツール呼び出し回数を制限することが推奨される。

```python
from llama_index.core.agent.workflow import AgentWorkflow

agent = AgentWorkflow.from_tools_or_functions(
    tools,
    llm=llm,
    system_prompt="...",
    max_function_calls=10,  # ツール呼び出し回数の上限
)
```

LlamaIndexのブログでは、エージェントが8回以上のツール呼び出しを行う場合はループに陥っている可能性があると警告している。

## 運用での学び（Production Lessons）

### スケール別のアプローチ選択

George He氏の発表では、コーパス規模に応じたアプローチ選択が示されている：

| コーパス規模 | 推奨アプローチ | 根拠 |
|-------------|--------------|------|
| 1-10件 | File Read中心 | 全文読み取りがトークン予算内に収まる |
| 10-100件 | Hybrid Retrieve + File Read | 初回検索で絞り込み、必要に応じて全文確認 |
| 100-10,000件 | 4ツールフル活用 | Grep・List Filesで効率的に探索空間を縮小 |
| 10,000件以上 | マネージドインデックス必須 | ローカル実装ではメモリ・レイテンシの制約に到達 |

### 増分同期の重要性

エンタープライズ環境では、文書群が日々更新される。LlamaParse Indexの増分同期（Incremental Sync）は、変更されたファイルのみを再処理する。公式ブログの例では、1,000件のフォルダに50件を追加した場合、50件のみがパイプラインを通過する。

フルリビルドを避けることで：
- パース処理のAPI呼び出しコストを95%削減（1,000件 → 50件の場合）
- インデックス更新時間を短縮
- Embedding生成のレート制限エラー（429）を回避

### パイプライン監視

Pipeline Observability機能により、各ステージ（パース → チャンキング → Embedding → インデックス格納）の処理状況をファイル単位で追跡できる。障害の切り分けにおいて、取り込み失敗（パースエラー）とワークフロー障害（エージェントの推論エラー）を区別することが重要であるとブログは述べている。

## 学術研究との関連（Academic Connection）

### 関連するアカデミック研究

Retrieval Harnessの設計は、以下の学術研究の流れと密接に関連している。

**1. Tool-Augmented LLMの系譜**

Schick et al.のToolformer（2023）以降、LLMに外部ツールを呼び出させる研究が活発化した。Retrieval Harnessの4ツールは、このTool-Augmented LLMの枠組みを検索領域に特化させたものと解釈できる。

**2. Self-RAG / Corrective RAG**

Asai et al.のSelf-RAG（2023）は、LLMが検索結果の品質を自己評価し、必要に応じて再検索する機構を導入した。Retrieval Harnessのマルチステップ探索は、この「検索結果を評価して次のアクションを決定する」という思想を、ツール選択の形で実現している。

**3. GRASP: 粒度に応じた検索ポリシー**

GRASP（[arXiv:2607.10463](https://arxiv.org/abs/2607.10463)）は、強化学習を用いてエージェントがlexical検索・semantic検索・コンテキスト拡張の中から最適なアクションを選択する手法を提案している。Retrieval Harnessの4ツールは、このような粒度に応じた検索戦略を**事前定義されたツールセット**として提供している点が異なる。

**4. Sen et al.の知見**

Sen et al.（[arXiv:2605.15184](https://arxiv.org/abs/2605.15184)）は、エージェントハーネスの設計がツール背後の検索アルゴリズム以上に性能に影響するという実験結果を報告しており、Retrieval Harnessのツール設計が重要であるという主張の裏付けとなっている。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

Retrieval Harness型のマルチステップ検索をAWSで実現する場合の推奨構成を示す。

**トラフィック量別の推奨構成**:

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト | 主要サービス |
|------|--------------|---------|-----------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $80-200 | Lambda + Bedrock + OpenSearch Serverless |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $500-1,200 | Lambda + ECS Fargate + OpenSearch + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $3,000-7,000 | EKS + Karpenter + OpenSearch + EC2 Spot |

**Small構成の詳細**（月額$80-200）:
- **Lambda**: マルチステップエージェントのオーケストレーション。1GB RAM、60秒タイムアウト（$25/月）
- **Bedrock**: Claude 3.5 Haiku（エージェント推論）+ text-embedding-3-large相当（$100/月）
- **OpenSearch Serverless**: ベクトル検索 + BM25ハイブリッド検索（$30/月、最低2 OCUで約$50だが低トラフィック時の従量課金あり）
- **DynamoDB**: ドキュメントメタデータ・grepインデックス保存（$10/月）
- **S3**: パース済みドキュメント保存（$5/月）

**Medium構成の詳細**（月額$500-1,200）:
- **ECS Fargate**: エージェントオーケストレーション。0.5 vCPU × 1GB RAM × 2タスク（$120/月）
- **OpenSearch**: t3.medium.search × 2ノード、ハイブリッド検索対応（$200/月）
- **Bedrock**: Claude 3.5 Sonnet（複雑なマルチステップ推論）（$500/月）
- **ElastiCache Redis**: ドキュメントメタデータキャッシュ、grep結果キャッシュ（$30/月）
- **Lambda**: 非同期パース・インデックス更新ジョブ（$30/月）

**Large構成の詳細**（月額$3,000-7,000）:
- **EKS**: コントロールプレーン（$72/月）
- **EC2 Spot Instances**: g5.xlarge × 2-4台、ローカルリランキングモデル実行（$800/月）
- **OpenSearch**: r6g.large.search × 3ノード、マルチAZ（$600/月）
- **Bedrock Batch**: 50%割引活用、バッチ処理向け（$2,500/月）
- **Karpenter**: 自動スケーリング（追加コストなし）

**コスト削減テクニック**:
- Spot Instances使用で最大90%削減（EKS + Karpenter）
- Reserved Instances購入で最大72%削減（1年コミット）
- Bedrock Batch API使用で50%削減（非リアルタイム処理）
- Prompt Caching有効化で30-90%削減（system prompt固定部分）
- OpenSearch Serverlessの自動スケーリングで低トラフィック時コスト削減

**コスト試算の注意事項**:
- 上記は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値です
- OpenSearch Serverlessは最低2 OCU（約$50/月）の固定コストが発生します
- マルチステップ検索ではBedrock呼び出し回数が単発RAGの3-5倍になる場合があります
- 最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認してください

### Terraformインフラコード

**Small構成（Serverless）: Lambda + Bedrock + OpenSearch Serverless**

```hcl
# --- OpenSearch Serverless（ハイブリッド検索） ---
resource "aws_opensearchserverless_collection" "docs" {
  name = "retrieval-harness-docs"
  type = "VECTORSEARCH"
}

resource "aws_opensearchserverless_security_policy" "encryption" {
  name = "docs-encryption"
  type = "encryption"
  policy = jsonencode({
    Rules = [{
      ResourceType = "collection"
      Resource      = ["collection/retrieval-harness-docs"]
    }]
    AWSOwnedKey = true
  })
}

resource "aws_opensearchserverless_access_policy" "data" {
  name = "docs-access"
  type = "data"
  policy = jsonencode([{
    Rules = [{
      ResourceType = "index"
      Resource      = ["index/retrieval-harness-docs/*"]
      Permission    = [
        "aoss:CreateIndex", "aoss:ReadDocument",
        "aoss:WriteDocument", "aoss:DescribeIndex"
      ]
    }]
    Principal = [aws_iam_role.lambda_agent.arn]
  }])
}

# --- IAMロール（最小権限） ---
resource "aws_iam_role" "lambda_agent" {
  name = "retrieval-harness-agent-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action    = "sts:AssumeRole"
      Effect    = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "agent_permissions" {
  role = aws_iam_role.lambda_agent.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
        Resource = "arn:aws:bedrock:ap-northeast-1::foundation-model/anthropic.claude-3-5-haiku*"
      },
      {
        Effect   = "Allow"
        Action   = ["aoss:APIAccessAll"]
        Resource = aws_opensearchserverless_collection.docs.arn
      },
      {
        Effect   = "Allow"
        Action   = ["dynamodb:GetItem", "dynamodb:Query", "dynamodb:Scan"]
        Resource = aws_dynamodb_table.doc_metadata.arn
      }
    ]
  })
}

# --- Lambda関数（エージェントオーケストレーション） ---
resource "aws_lambda_function" "agent" {
  filename      = "agent.zip"
  function_name = "retrieval-harness-agent"
  role          = aws_iam_role.lambda_agent.arn
  handler       = "index.handler"
  runtime       = "python3.12"
  timeout       = 60
  memory_size   = 1024

  environment {
    variables = {
      BEDROCK_MODEL_ID     = "anthropic.claude-3-5-haiku-20241022-v1:0"
      OPENSEARCH_ENDPOINT  = aws_opensearchserverless_collection.docs.collection_endpoint
      DYNAMODB_TABLE       = aws_dynamodb_table.doc_metadata.name
      MAX_TOOL_CALLS       = "10"
    }
  }
}

# --- DynamoDB（ドキュメントメタデータ） ---
resource "aws_dynamodb_table" "doc_metadata" {
  name         = "doc-metadata"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "file_id"

  attribute {
    name = "file_id"
    type = "S"
  }

  ttl {
    attribute_name = "expire_at"
    enabled        = true
  }
}

# --- CloudWatch アラーム ---
resource "aws_cloudwatch_metric_alarm" "agent_timeout" {
  alarm_name          = "agent-timeout-rate"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 2
  metric_name         = "Duration"
  namespace           = "AWS/Lambda"
  period              = 300
  statistic           = "Average"
  threshold           = 45000
  alarm_description   = "エージェント平均実行時間45秒超過（60秒タイムアウトに接近）"

  dimensions = {
    FunctionName = aws_lambda_function.agent.function_name
  }
}
```

**Large構成（Container）: EKS + Karpenter + OpenSearch**

```hcl
# --- EKSクラスタ ---
module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.0"

  cluster_name    = "retrieval-harness-cluster"
  cluster_version = "1.31"

  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets

  cluster_endpoint_public_access = true
  enable_cluster_creator_admin_permissions = true
}

# --- Karpenter（Spot優先スケーリング） ---
resource "kubectl_manifest" "karpenter_nodepool" {
  yaml_body = <<-YAML
    apiVersion: karpenter.sh/v1
    kind: NodePool
    metadata:
      name: spot-reranker
    spec:
      template:
        spec:
          requirements:
            - key: karpenter.sh/capacity-type
              operator: In
              values: ["spot"]
            - key: node.kubernetes.io/instance-type
              operator: In
              values: ["g5.xlarge", "g5.2xlarge"]
          limits:
            cpu: "32"
            memory: "128Gi"
      disruption:
        consolidationPolicy: WhenEmptyOrUnderutilized
        consolidateAfter: 30s
  YAML
}

# --- OpenSearch（マルチAZ） ---
resource "aws_opensearch_domain" "search" {
  domain_name    = "retrieval-harness"
  engine_version = "OpenSearch_2.17"

  cluster_config {
    instance_type          = "r6g.large.search"
    instance_count         = 3
    zone_awareness_enabled = true

    zone_awareness_config {
      availability_zone_count = 3
    }
  }

  ebs_options {
    ebs_enabled = true
    volume_size = 100
    volume_type = "gp3"
  }

  encrypt_at_rest { enabled = true }
  node_to_node_encryption { enabled = true }
}

# --- AWS Budgets ---
resource "aws_budgets_budget" "monthly" {
  name         = "retrieval-harness-monthly"
  budget_type  = "COST"
  limit_amount = "7000"
  limit_unit   = "USD"
  time_unit    = "MONTHLY"

  notification {
    comparison_operator       = "GREATER_THAN"
    threshold                 = 80
    threshold_type            = "PERCENTAGE"
    notification_type         = "ACTUAL"
    subscriber_email_addresses = ["ops@example.com"]
  }
}
```

### セキュリティベストプラクティス

**本番環境での推奨設定**:

1. **ネットワークセキュリティ**:
   - EKS: `cluster_endpoint_public_access = false`に設定（VPN/Direct Connect経由）
   - OpenSearch: VPCエンドポイント経由のみアクセス許可
   - Lambda: VPC内配置、パブリックサブネット不使用

2. **認証・認可**:
   - IAMロール: 最小権限の原則（Bedrockの特定モデルIDのみ許可）
   - OpenSearch: Fine-Grained Access Controlでインデックス単位の権限制御
   - Service Account: Kubernetes RBAC + IRSA

3. **シークレット管理**:
   - AWS Secrets Manager使用、環境変数へのハードコード禁止
   - シークレットローテーション有効化（90日ごと推奨）
   - Terraform State: S3バックエンド + KMS暗号化

4. **データ保護**:
   - 転送中の暗号化: TLS 1.2以上必須
   - 保管中の暗号化: OpenSearch/DynamoDB/S3全てKMS暗号化
   - ドキュメント内のPII検出: Amazon Comprehend連携を検討

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:
```sql
-- マルチステップ検索のツール呼び出し回数分析
fields @timestamp, query_id, tool_name, step_number
| stats count(*) as call_count by query_id
| filter call_count > 5
| sort call_count desc
| limit 20

-- ハイブリッド検索のレイテンシ分析（P95, P99）
fields @timestamp, tool_name, duration_ms
| filter tool_name = "hybrid_retrieve"
| stats pct(duration_ms, 95) as p95, pct(duration_ms, 99) as p99 by bin(5m)
```

**CloudWatch アラーム（コスト重視）**:
```python
import boto3

cloudwatch = boto3.client('cloudwatch')

cloudwatch.put_metric_alarm(
    AlarmName='agent-tool-calls-spike',
    ComparisonOperator='GreaterThanThreshold',
    EvaluationPeriods=1,
    MetricName='ToolCallCount',
    Namespace='RetrievalHarness',
    Period=3600,
    Statistic='Sum',
    Threshold=10000,
    ActionsEnabled=True,
    AlarmActions=['arn:aws:sns:ap-northeast-1:123456789:cost-alerts'],
    AlarmDescription='ツール呼び出し回数異常（コスト急増の可能性）'
)

cloudwatch.put_metric_alarm(
    AlarmName='bedrock-token-spike',
    ComparisonOperator='GreaterThanThreshold',
    EvaluationPeriods=1,
    MetricName='TokenUsage',
    Namespace='AWS/Bedrock',
    Period=3600,
    Statistic='Sum',
    Threshold=500000,
    AlarmDescription='Bedrockトークン使用量異常（マルチステップ検索のループの可能性）'
)
```

**X-Ray トレーシング設定**:
```python
from aws_xray_sdk.core import xray_recorder
from aws_xray_sdk.core import patch_all

patch_all()

@xray_recorder.capture('retrieval_harness_step')
def execute_tool(tool_name: str, params: dict) -> dict:
    """Retrieval Harnessの各ツール呼び出しをトレースする"""
    xray_recorder.put_annotation('tool_name', tool_name)
    xray_recorder.put_metadata('params', params)

    result = call_retrieval_api(tool_name, params)

    xray_recorder.put_metadata('result_count', len(result.get('matches', [])))
    xray_recorder.put_annotation('step_number', params.get('step', 0))
    return result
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
    ]
)

for result in response['ResultsByTime']:
    for group in result['Groups']:
        service = group['Keys'][0]
        cost = float(group['Metrics']['UnblendedCost']['Amount'])
        if cost > 100:
            print(f"⚠️  {service}: ${cost:.2f}/日")
```

### コスト最適化チェックリスト

**アーキテクチャ選択（トラフィック量で判断）**:
- [ ] ~100 req/日 → Lambda + OpenSearch Serverless（Serverless）- $80-200/月
- [ ] ~1000 req/日 → ECS Fargate + OpenSearch（Hybrid）- $500-1,200/月
- [ ] 10000+ req/日 → EKS + Spot + OpenSearch（Container）- $3,000-7,000/月

**リソース最適化**:
- [ ] EC2: Spot Instances優先（リランキングモデル実行用、最大90%削減）
- [ ] Reserved Instances: OpenSearch 1年コミットで最大72%削減
- [ ] Lambda: メモリサイズ最適化（CloudWatch Insights分析）
- [ ] ECS/EKS: 夜間・週末のスケールダウン
- [ ] OpenSearch Serverless: 低トラフィック時の自動OCU削減

**LLMコスト削減**:
- [ ] Bedrock Batch API: 非リアルタイム処理に50%割引適用
- [ ] Prompt Caching: system promptの固定部分（ツール定義等）をキャッシュ
- [ ] モデル選択: 簡易質問はHaiku、複雑なマルチステップはSonnet
- [ ] max_tool_calls制限: エージェントループ防止でトークン消費抑制

**監視・アラート（コスト異常の即時検知）**:
- [ ] AWS Budgets: 月額予算設定（80%で警告、100%でアラート）
- [ ] CloudWatch: ツール呼び出し回数スパイク検知
- [ ] Cost Anomaly Detection: 自動異常検知（機械学習ベース）
- [ ] 日次コストレポート: Bedrock/OpenSearch/Lambda別内訳

**リソース管理**:
- [ ] 未使用インデックス削除: OpenSearch Serverless Collection
- [ ] タグ戦略: 環境別（dev/staging/prod）、プロジェクト別
- [ ] S3ライフサイクル: 古いパース結果の自動削除（90日）
- [ ] DynamoDB TTL: grepキャッシュの自動期限切れ

## まとめと実践への示唆

**Retrieval Harnessの設計上の要点**:

1. **ファイルシステムのアナロジー**: ベクトル検索を「ファイルシステム操作」に拡張することで、エージェントがより柔軟に文書群を探索できるようになった
2. **段階的な情報収集**: 全情報を一度に取得するのではなく、必要に応じてツールを組み合わせる設計がトークン効率とレイテンシのバランスを実現している
3. **Grep vs. Embeddingsの止揚**: 二項対立ではなく、ハイブリッドアプローチとして4つのツールを統合している
4. **スケーラビリティの二重設計**: ローカル再現可能な設計思想と、マネージドインフラストラクチャによるスケーラブルな実運用を両立している

**制約と注意点**:
- 2026年12月時点でベータ版であり、APIスキーマやパラメータの変更が発生する可能性がある
- 定量的なベンチマーク（レイテンシ、精度、コスト比較）はLlamaIndex社から公式に公開されていない
- マルチステップ検索は単発検索より必然的にレイテンシが増大するため、リアルタイム要件の厳しいアプリケーションでは使い分けが必要である

## 参考文献

- **Blog URL**: [LlamaParse Retrieval Harness: Filesystem Primitives for AI Agents](https://www.llamaindex.ai/blog/announcing-retrieval-harness)
- **legal-kb Reference App**: [LlamaIndex legal-kb: Agentic Retrieval over Index v2](https://www.marktechpost.com/2026/07/05/llamaindex-legal-kb-agentic-retrieval-over-index-v2-with-retrieve-find-read-and-grep-tools/)
- **Is Grep All You Need?**: [Lexical vs Semantic Search for Agents](https://www.llamaindex.ai/blog/is-grep-all-you-need-lexical-vs-sematic-search-for-agents)
- **Did Filesystem Tools Kill Vector Search?**: [LlamaIndex Blog](https://www.llamaindex.ai/blog/did-filesystem-tools-kill-vector-search)
- **Sen et al.**: [Is Grep All You Need? How Agent Harnesses Reshape Agentic Search (arXiv:2605.15184)](https://arxiv.org/abs/2605.15184)
- **Singh et al.**: [Agentic Retrieval-Augmented Generation: A Survey (arXiv:2501.09136)](https://arxiv.org/abs/2501.09136)
- **Related Zenn article**: [LlamaParse v2×Retrieval Harnessで構築するドキュメントRAG実践ガイド](https://zenn.dev/0h_n0/articles/1813954f2c02ca)
