---
layout: post
title: "Semantic KernelとMicrosoft.Extensions.AI「Better Together」統合戦略の解説"
description: "Microsoft公式ブログ「Better Together」Part 1を深掘りし、MEAIとSemantic Kernelの階層関係・IChatClient統合・移行パターンを解説する"
categories: [blog, tech_blog]
tags: [SemanticKernel, Microsoft.Extensions.AI, IChatClient, dotnet, AI, middleware]
date: 2026-12-08 09:00:00 +0900
source_type: tech_blog
source_domain: devblogs.microsoft.com
source_url: https://devblogs.microsoft.com/semantic-kernel/semantic-kernel-and-microsoft-extensions-ai-better-together-part-1/
zenn_article: 7528f90d76fbc3
zenn_url: https://zenn.dev/0h_n0/articles/7528f90d76fbc3
math: true
mermaid: true
target_audience: "修士学生レベル"
---

## ブログ概要（Summary）

本記事は [Semantic Kernel and Microsoft.Extensions.AI: Better Together (Part 1)](https://devblogs.microsoft.com/semantic-kernel/semantic-kernel-and-microsoft-extensions-ai-better-together-part-1/) の解説記事です。

Microsoft Agent Framework/Semantic KernelチームのPrincipal Software EngineerであるRoger Barreto氏が2025年5月21日に公開したこのブログ記事は、Microsoft.Extensions.AI（以下MEAI）とSemantic Kernel（以下SK）の関係性を整理し、両者を組み合わせることで.NETにおけるAIアプリケーション開発がどのように統一されるかを示しています。Barreto氏によれば、MEAIは基盤レイヤーとして`IChatClient`などの共通インターフェースを提供し、SKはその上に構築される専門SDKとして位置づけられています。

この記事は [Zenn記事: Semantic Kernel×Microsoft.Extensions.AIでプロバイダー非依存AIアプリを構築する](https://zenn.dev/0h_n0/articles/7528f90d76fbc3) の深掘りです。

## 情報源

- **種別**: 企業テックブログ（Microsoft DevBlog）
- **URL**: [https://devblogs.microsoft.com/semantic-kernel/semantic-kernel-and-microsoft-extensions-ai-better-together-part-1/](https://devblogs.microsoft.com/semantic-kernel/semantic-kernel-and-microsoft-extensions-ai-better-together-part-1/)
- **組織**: Microsoft Agent Framework / Semantic Kernel チーム
- **著者**: Roger Barreto（Principal Software Engineer、Semantic Kernel創設コアエンジニア）
- **発表日**: 2025年5月21日
- **シリーズ**: Better Together 全2部構成のPart 1

## 技術的背景（Technical Background）

### なぜ統合が必要とされたのか

.NETにおけるAI開発は、2023年のSemantic Kernelの登場以降、急速に発展してきました。しかし、SKが独自に定義していた`IChatCompletionService`や`ITextEmbeddingGenerationService`といった抽象化は、SK固有の型であり、他の.NETライブラリとの相互運用性に制約がありました。

Barreto氏のブログによれば、MEAIパッケージがSKより先にリリースされた後、SK側がMEAIの型を採用する形で統合が進められました。この過渡期に「MEAIはSKを置き換えるのか」「どちらを使うべきか」という混乱が開発者の間で広がったとされています。

### MEAIとSKの階層関係

Barreto氏はこの関係を2つのアナロジーで説明しています。

1つ目は、`System.Net.Http`（基盤）と`ASP.NET Core MVC`（高レベルフレームワーク）の関係です。`System.Net.Http`はHTTP通信の基本プリミティブを提供し、`ASP.NET Core MVC`はその上にルーティングやモデルバインディングなどの高機能を構築しています。MEAIとSKの関係もこれと同様です。

```mermaid
graph TB
    A["アプリケーションコード"] --> B["Semantic Kernel（専門SDK）"]
    A --> C["Microsoft.Extensions.AI（基盤SDK）"]
    B --> C
    C --> D["OpenAI"]
    C --> E["Azure OpenAI"]
    C --> F["Ollama"]
    C --> G["その他プロバイダー"]
```

2つ目のアナロジーとして、MEAIは「交換型（exchange types）」を提供するライブラリとして位置づけられています。つまり、ライブラリが公開・消費するための共通型であり、オーケストレータやエージェントフレームワークが相互運用するための基盤です。

**制約事項**: この関係性により、MEAIだけで十分なケースとSKが必要なケースが明確に分かれます。Plugin、プロンプトテンプレート、ワークフロー自動化が不要なシンプルなAIコールであればMEAIのみで対応可能ですが、エージェントやオーケストレーション機能が必要な場合はSKが必要です。

## 実装アーキテクチャ（Architecture）

### IChatClient統合の全体像

Barreto氏のブログによると、SKのIChatClient統合は以下の6つの領域にわたっています。

#### 1. チャット補完（Chat Completion）

SK側のKernelビルダー拡張メソッドとして`AddOpenAIChatClient()`、`AddAzureOpenAIChatClient()`が追加され、MEAIの`IChatClient`実装がDIコンテナに登録されるようになりました。

```csharp
// MEAI互換のDI登録（SK v1.71以降）
var builder = WebApplication.CreateBuilder(args);

// OpenAI の場合
builder.Services.AddKernel()
    .AddOpenAIChatClient("gpt-4o", apiKey: builder.Configuration["OpenAI:ApiKey"]!);

// Azure OpenAI の場合
builder.Services.AddKernel()
    .AddAzureOpenAIChatClient(
        "gpt-4o",
        endpoint: builder.Configuration["AzureOpenAI:Endpoint"]!,
        apiKey: builder.Configuration["AzureOpenAI:ApiKey"]!);
```

また、`ChatCompletionAgent`は`IChatCompletionService`と`IChatClient`の双方で動作可能です。これにより、既存のSKコードを変更せずにMEAIのパイプラインに段階的に移行できます。

#### 2. 埋め込み生成（Embedding Generation）

SKの`ITextEmbeddingGenerationService`はMEAIの`IEmbeddingGenerator<string, Embedding<float>>`に置き換えられる方針です。ブログによれば、旧インターフェースにはすでにObsoleteマーキングが適用されています。

```csharp
// 新しいMEAI互換の登録
builder.Services.AddKernel()
    .AddOpenAIEmbeddingGenerator("text-embedding-3-small", apiKey);

// MEAI インターフェースとして取得
var generator = services.GetRequiredService<IEmbeddingGenerator<string, Embedding<float>>>();
```

SK側では旧インターフェースと新インターフェースの間に変換用拡張メソッドが提供されており、後方互換性が保たれています。

#### 3. 関数呼び出し（Function Calling）

型の対応関係が整理されています。

| Semantic Kernel | Microsoft.Extensions.AI | 関係 |
|----------------|------------------------|------|
| `KernelFunction` | `AIFunction` | 継承（KernelFunctionはAIFunctionのサブクラス） |
| `KernelArguments` | `AIFunctionArguments` | 継承 |
| `ChatMessageContent` | `ChatMessage` | 変換メソッド提供 |

`UseKernelFunctionInvocation`ミドルウェアを使用することで、任意の`IChatClient`がKernel関数を呼び出せるようになり、プロトコル変換が自動的に処理されます。逆方向の変換として、外部ライブラリが提供する`AIFunction`を`AsKernelFunction()`でSKのプラグインに変換することも可能です。

#### 4. コンテンツ型の変換

`ChatMessageContent`はMEAIの`ChatMessage`との間で双方向変換が可能であり、テキスト、画像、関数呼び出しを含むすべてのコンテンツ型がサポートされています。ストリーミングにはMEAIの`ChatResponseUpdate`が使用されます。

#### 5. サービス選択

新しい`IChatClientSelector`抽象化により、Kernelインスタンスが`IChatClient`サービスの検出と選択を行えます。DIコンテナに登録された`IChatClient`はKernelセレクタから自動的に参照可能です。

#### 6. ミドルウェアパイプライン

ブログでは直接的なミドルウェアの詳細には踏み込んでいませんが、MEAIの設計がASP.NETのパターン（依存性注入、ミドルウェア、マルチプロバイダーサポート）に従っていることが言及されています。

```csharp
// ChatClientBuilder によるミドルウェアパイプライン
builder.Services.AddChatClient(services =>
    new OpenAIChatClient("gpt-4o", apiKey)
        .AsBuilder()
        .UseDistributedCache(services.GetRequiredService<IDistributedCache>())
        .UseOpenTelemetry(sourceName: "MyApp.AI")
        .UseLogging(services.GetRequiredService<ILoggerFactory>())
        .UseFunctionInvocation()
        .Build(services));
```

### 移行戦略

Barreto氏は段階的な移行を推奨しています。

1. **現在の設定を維持**: コネクタ拡張メソッドが新しいMEAI型を自動登録するため、既存のSKコードはそのまま動作
2. **新規コードでMEAI型を使用**: `IChatClient`と`IEmbeddingGenerator<string, Embedding<float>>`を新規コードで直接利用
3. **変換メソッドの活用**: 移行期間中はSKの変換拡張メソッドを利用し、旧インターフェースからの橋渡しを行う

**注意点**: ブログでは「重複する抽象化は段階的に廃止される」と述べられていますが、具体的なタイムラインは示されていません。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

MEAI + Semantic Kernelベースの.NET AIアプリケーションをAWS上で構築する場合のトラフィック量別推奨構成を示します。

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト目安 | 主要サービス |
|------|--------------|---------|-------------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $50-150 | Lambda (.NET 8) + Bedrock + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $300-800 | Lambda + ECS Fargate (.NET 8) + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $2,000-5,000 | EKS + Karpenter + EC2 Spot |

**Small構成の詳細（月額$50-150）**:
- **Lambda**: .NET 8 AOTコンパイル、1GB RAM、30秒タイムアウト（$20/月）
- **Bedrock**: Claude 3.5 Haiku、Prompt Caching有効（$80/月）
- **DynamoDB**: On-Demand（$10/月）
- **CloudWatch**: 基本監視（$5/月）
- **API Gateway**: REST API（$5/月）

**Medium構成の詳細（月額$300-800）**:
- **Lambda**: イベント駆動処理（$50/月）
- **ECS Fargate**: 0.5 vCPU、1GB RAM × 2タスク、.NET 8ランタイム（$120/月）
- **Bedrock**: Claude 3.5 Sonnet、Batch API活用（$400/月）
- **ElastiCache Redis**: cache.t3.micro、IChatClientレスポンスキャッシュ（$15/月）
- **ALB**: Application Load Balancer（$20/月）

**Large構成の詳細（月額$2,000-5,000）**:
- **EKS**: コントロールプレーン（$72/月）
- **EC2 Spot Instances**: c6i.xlarge × 2-4台（平均$300/月、最大90%削減）
- **Karpenter**: 自動スケーリング（追加コストなし）
- **Bedrock Batch**: 50%割引活用（$2,000/月）
- **S3**: MEAIミドルウェアキャッシュストレージ（$20/月）
- **CloudWatch + X-Ray**: 詳細監視（$100/月）

**コスト試算の注意事項**: 上記は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値です。実際のコストはトラフィックパターン、リージョン、バースト使用量により変動します。最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認してください。

### Terraformインフラコード

**Small構成（Serverless）: Lambda (.NET 8) + Bedrock + DynamoDB**

```hcl
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "meai-sk-vpc"
  cidr = "10.0.0.0/16"
  azs  = ["ap-northeast-1a", "ap-northeast-1c"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]

  enable_nat_gateway   = false
  enable_dns_hostnames = true
}

resource "aws_iam_role" "lambda_bedrock" {
  name = "meai-sk-lambda-bedrock-role"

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

resource "aws_lambda_function" "meai_handler" {
  filename      = "lambda.zip"
  function_name = "meai-sk-handler"
  role          = aws_iam_role.lambda_bedrock.arn
  handler       = "bootstrap"
  runtime       = "dotnet8"
  timeout       = 60
  memory_size   = 1024

  environment {
    variables = {
      BEDROCK_MODEL_ID    = "anthropic.claude-3-5-haiku-20241022-v1:0"
      DYNAMODB_TABLE      = aws_dynamodb_table.cache.name
      ENABLE_PROMPT_CACHE = "true"
    }
  }
}

resource "aws_dynamodb_table" "cache" {
  name         = "meai-sk-cache"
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
  alarm_name          = "meai-sk-lambda-cost-spike"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "Duration"
  namespace           = "AWS/Lambda"
  period              = 3600
  statistic           = "Sum"
  threshold           = 100000
  alarm_description   = "Lambda実行時間異常（コスト急増の可能性）"

  dimensions = {
    FunctionName = aws_lambda_function.meai_handler.function_name
  }
}
```

**Large構成（Container）**: EKS + Karpenter + Spot InstancesはSmall構成をベースに、EKSモジュール（`terraform-aws-modules/eks/aws ~> 20.0`、EKS 1.31）、KarpenterのNodePool（Spot優先、c6i.xlarge/c6i.2xlarge、CPU上限32、メモリ上限128Gi、アイドル30秒でスケールダウン）、AWS Budgets（月額$5,000上限、80%で警告）を追加します。

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:

```sql
fields @timestamp, model_id, input_tokens, output_tokens
| stats sum(input_tokens + output_tokens) as total_tokens by bin(1h)
| filter total_tokens > 100000

fields @timestamp, duration_ms
| stats pct(duration_ms, 95) as p95, pct(duration_ms, 99) as p99 by bin(5m)
```

**CloudWatch アラーム（Python）**:

```python
import boto3

cloudwatch = boto3.client('cloudwatch')

cloudwatch.put_metric_alarm(
    AlarmName='meai-sk-bedrock-token-spike',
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

**X-Rayトレーシング**: `aws_xray_sdk`の`patch_all()`でboto3を自動計装し、`@xray_recorder.capture`デコレータでBedrock呼び出しごとにモデル名・プロンプト長・トークン数をアノテーション/メタデータとして記録します。

### コスト最適化チェックリスト

**アーキテクチャ選択**:
- [ ] ~100 req/日 → Lambda + Bedrock（Serverless）$50-150/月
- [ ] ~1,000 req/日 → ECS Fargate + Bedrock（Hybrid）$300-800/月
- [ ] 10,000+ req/日 → EKS + Spot Instances（Container）$2,000-5,000/月

**リソース最適化**:
- [ ] EC2: Spot Instances優先（Karpenter自動管理で最大90%削減）
- [ ] Reserved Instances: 1年コミットで最大72%削減
- [ ] Savings Plans: Compute Savings Plans検討
- [ ] Lambda: .NET 8 AOTコンパイルでコールドスタート削減
- [ ] ECS/EKS: アイドルタイムのスケールダウン

**LLMコスト削減**:
- [ ] Bedrock Batch API: 50%割引（非リアルタイム処理）
- [ ] Prompt Caching: MEAIのDistributedCacheミドルウェアで30-90%削減
- [ ] モデル選択: 開発はHaiku ($0.25/MTok)、本番複雑タスクはSonnet ($3/MTok)
- [ ] max_tokens設定で過剰生成防止

**監視・アラート**:
- [ ] AWS Budgets: 月額予算設定（80%で警告、100%でアラート）
- [ ] CloudWatch: トークン使用量スパイク検知
- [ ] Cost Anomaly Detection: 自動異常検知
- [ ] 日次コストレポート: SNS/Slackへ自動送信

**リソース管理**:
- [ ] 未使用リソース: Lambda Insights, Trusted Advisor活用
- [ ] タグ戦略: 環境別（dev/staging/prod）でコスト可視化
- [ ] ライフサイクル: S3キャッシュ30日自動削除
- [ ] 開発環境: 夜間停止（Auto Start/Stop）

## パフォーマンス最適化（Performance）

### MEAIミドルウェアのオーバーヘッド

Barreto氏のブログではミドルウェアパイプラインの具体的なベンチマーク結果は示されていません。ただし、MEAIの設計はASP.NETのミドルウェアパイプラインを踏襲しており、各ミドルウェアのオーバーヘッドはリクエストあたり数マイクロ秒程度と想定されます。LLM API呼び出し自体のレイテンシ（通常数百ミリ秒〜数秒）と比較すると無視できるレベルです。

**最適化のポイント**:
- **キャッシュ配置**: `UseDistributedCache`をパイプラインの最初に配置し、キャッシュヒット時にLLMコールを完全にスキップ
- **テレメトリ配置**: キャッシュの後ろに配置することで、キャッシュヒット時のテレメトリノイズを削減
- **関数呼び出しの位置**: `UseFunctionInvocation`をパイプライン最後に配置し、LLMとの直接やり取りの直前で関数呼び出しを処理

### .NET固有の最適化

- **.NET 8 AOTコンパイル**: Lambda環境でのコールドスタートを大幅に短縮
- **`IAsyncEnumerable`によるストリーミング**: `GetStreamingResponseAsync`でメモリ効率の高いストリーミング処理
- **DIコンテナのシングルトン登録**: `IChatClient`をシングルトンとして登録し、接続プールを再利用

## 運用での学び（Production Lessons）

### 段階的移行の重要性

Barreto氏のブログで示された移行戦略は、既存のSKアプリケーションを段階的にMEAI互換に移行するアプローチです。一度にすべてを書き換えるのではなく、DI登録の変更から始めて徐々にMEAI型を採用していく方法が推奨されています。

**運用上の注意点**:
- `AsChatClient()`で変換したクライアントはSKのフィルター（Function Invocation Filter等）を経由しないため、SKフィルターに依存したロジックがある場合はMEAIミドルウェアでの再実装が必要
- `PromptExecutionSettings`はMEAI側では`ChatOptions`に対応するため、設定の移行が必要
- keyed serviceの解決に失敗するケースがあり、`AddKeyedSingleton<IChatClient>`による明示的登録で解決

### モニタリング戦略

MEAIのOpenTelemetryミドルウェアを活用したモニタリングが推奨されます。`UseOpenTelemetry`でActivitySourceを登録し、Application InsightsやAspireダッシュボードでLLMインタラクションを追跡できます。

## 学術研究との関連（Academic Connection）

MEAIとSKの統合アーキテクチャは、ソフトウェア工学における「ストラテジーパターン」と「デコレータパターン」の組み合わせに基づいています。

- **Guranら（2024）**「Towards a Middleware for Large Language Models」（arXiv:2411.14513）では、LLMアプリケーションにおけるミドルウェアの必要性が議論されており、MEAIの`ChatClientBuilder`パイプラインはこの方向性を.NETエコシステム内で実現したものと捉えることができます。
- **Romanら（2026）**「Orchestral AI: A Framework for Agent Orchestration」（arXiv:2601.02577）では、プロバイダー間のメッセージ・ツール・使用量の統一表現が提案されており、MEAIの`IChatClient`が解決しようとしている問題と共通しています。

**MEAIのアプローチの特徴**: 学術的なフレームワークが多言語・多プラットフォーム対応を目指すのに対し、MEAIは.NETエコシステム内に特化することで、DIコンテナ統合やASP.NETのミドルウェアパターンとの一貫性を実現しています。

## まとめと実践への示唆

Barreto氏のブログが示す「Better Together」の中核メッセージは、MEAIとSKは競合ではなく補完関係にあるという点です。MEAIは`IChatClient`を中心としたプロバイダー非依存の基盤を提供し、SKはその上にエージェント・プラグイン・ワークフローの高度な機能を構築します。

**実践への推奨事項**:
- 新規プロジェクトではDI登録を最初からMEAI互換（`AddOpenAIChatClient`系）で行う
- 既存SKプロジェクトは段階的に移行し、まずDI登録を変更してから新規コードでMEAI型を使用する
- `ChatClientBuilder`でミドルウェアパイプラインを構築し、横断的関心事をビジネスロジックから分離する

**制約事項**: ブログでは具体的な廃止タイムラインが示されていないため、SK固有の型がいつまでサポートされるかは不明確です。また、ブログ自体がシリーズのPart 1であり、実装の詳細はPart 2で扱われています。

## 参考文献

- **Blog URL**: [Semantic Kernel and Microsoft.Extensions.AI: Better Together (Part 1)](https://devblogs.microsoft.com/semantic-kernel/semantic-kernel-and-microsoft-extensions-ai-better-together-part-1/)
- **Part 2**: [Better Together (Part 2)](https://devblogs.microsoft.com/semantic-kernel/semantic-kernel-and-microsoft-extensions-ai-better-together-part-2/)
- **Microsoft.Extensions.AI 公式ドキュメント**: [https://learn.microsoft.com/dotnet/ai/microsoft-extensions-ai](https://learn.microsoft.com/dotnet/ai/microsoft-extensions-ai)
- **Related Zenn article**: [https://zenn.dev/0h_n0/articles/7528f90d76fbc3](https://zenn.dev/0h_n0/articles/7528f90d76fbc3)
- **GitHub: microsoft/semantic-kernel**: [https://github.com/microsoft/semantic-kernel](https://github.com/microsoft/semantic-kernel)
- **arXiv:2411.14513**: [Towards a Middleware for Large Language Models](https://arxiv.org/abs/2411.14513)
- **arXiv:2601.02577**: [Orchestral AI: A Framework for Agent Orchestration](https://arxiv.org/abs/2601.02577)
