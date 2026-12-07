---
layout: post
title: ".NET AI Essentials解説: Microsoft.Extensions.AIを中心とした4つのビルディングブロック"
description: "Jeremy Likness氏が解説する.NET AIエコシステムの基盤構成要素。IChatClient、構造化出力、ミドルウェアパイプライン、マルチモーダル対応を詳説"
categories: [blog, tech_blog]
tags: [dotnet, Microsoft.Extensions.AI, IChatClient, Semantic Kernel, middleware, OpenTelemetry, multimodal]
date: 2026-12-08 10:00:00 +0900
source_type: tech_blog
source_domain: devblogs.microsoft.com
source_url: https://devblogs.microsoft.com/dotnet/dotnet-ai-essentials-the-core-building-blocks-explained/
zenn_article: 7528f90d76fbc3
zenn_url: https://zenn.dev/0h_n0/articles/7528f90d76fbc3
math: true
mermaid: true
target_audience: "修士学生レベル"
---

## ブログ概要（Summary）

本記事は [.NET AI Essentials — The Core Building Blocks Explained](https://devblogs.microsoft.com/dotnet/dotnet-ai-essentials-the-core-building-blocks-explained/) の解説記事です。

Jeremy Likness氏（Microsoft Principal Program Manager, .NET AI experience担当）が2026年1月28日に公開したこのブログ記事では、.NET AIエコシステムを構成する4つのビルディングブロックが体系的に紹介されている。記事はMicrosoft.Extensions.AI（MEAI）に焦点を当てた全4回シリーズの第1回であり、`IChatClient`インターフェースによるプロバイダー統一、構造化出力、ミドルウェアパイプライン、マルチモーダル対応について具体的なコード例とともに解説している。

この記事は [Zenn記事: Semantic Kernel×Microsoft.Extensions.AIでプロバイダー非依存AIアプリを構築する](https://zenn.dev/0h_n0/articles/7528f90d76fbc3) の深掘りです。

## 情報源

- **種別**: 企業テックブログ（Microsoft .NET Blog）
- **URL**: [https://devblogs.microsoft.com/dotnet/dotnet-ai-essentials-the-core-building-blocks-explained/](https://devblogs.microsoft.com/dotnet/dotnet-ai-essentials-the-core-building-blocks-explained/)
- **組織**: Microsoft .NET チーム
- **著者**: Jeremy Likness（Principal Program Manager）
- **発表日**: 2026年1月28日

## 技術的背景（Technical Background）

### なぜ.NET AIビルディングブロックが必要か

LLMを.NETアプリケーションに組み込む場合、開発者はプロバイダーごとに異なるSDKを扱う必要があった。OpenAI、Azure OpenAI、Ollamaなど各プロバイダーが独自のクライアントライブラリとAPIを提供しており、プロバイダーの切り替えにはアプリケーション全体の修正が必要になる場合があった。

Likness氏のブログ記事によると、Microsoftはこの課題に対し、4つのビルディングブロックで構成される階層的なアーキテクチャを提示している。

### 4つのビルディングブロック

```mermaid
graph TB
    A["アプリケーションコード"] --> B["Microsoft Agent Framework"]
    A --> C["Model Context Protocol (MCP)"]
    B --> D["Microsoft.Extensions.VectorData"]
    B --> E["Microsoft.Extensions.AI"]
    C --> E
    D --> E
    E --> F["OpenAI / Azure OpenAI"]
    E --> G["Ollama / ローカルLLM"]
    E --> H["その他プロバイダー"]
```

| # | ビルディングブロック | 役割 | 記事での扱い |
|---|---------------------|------|-------------|
| 1 | **Microsoft.Extensions.AI** | LLMへの統一アクセス層。`IChatClient`インターフェース提供 | 本記事で詳説 |
| 2 | **Microsoft.Extensions.VectorData** | セマンティック検索と埋め込みの永続化 | 次回記事で解説予定 |
| 3 | **Microsoft Agent Framework** | エージェントワークフロー構築 | シリーズ第3回で解説予定 |
| 4 | **Model Context Protocol (MCP)** | 外部ツール・データソースとの相互運用 | シリーズ第4回で解説予定 |

注目すべき点として、Likness氏はSemantic Kernelをこの4つのビルディングブロックの一つとしては位置づけていない。ブログ記事内でSemantic Kernelは「MEAIがSemantic Kernelチームが導入したプリミティブを置き換える」という形で言及されるにとどまっている。これはSemantic Kernelが不要になったという意味ではなく、基盤レイヤーの抽象化がMEAIに統一されるという方針を示している。

### MEAIとSemantic Kernelの関係

ブログ記事の記述に基づくと、MEAIは低レベルの抽象化レイヤーであり、Semantic Kernelはその上に構築される高レベルSDKである。従来Semantic Kernel独自だった`IChatCompletionService`や`ITextEmbeddingGenerationService`といったインターフェースは、MEAIの`IChatClient`と`IEmbeddingGenerator<string, Embedding<float>>`に段階的に置き換えられる方針である。

**制約事項**: この記事は4回シリーズの第1回であり、VectorData、Agent Framework、MCPの詳細は後続記事に委ねられている。したがって4つのブロックの相互関係やComposition Patternの全体像は本記事単体では把握できない。

## 実装アーキテクチャ（Architecture）

### IChatClientインターフェースの基本

Likness氏のブログ記事によると、MEAIの中核は`IChatClient`インターフェースである。プロバイダーごとの実装方法は以下のように異なる。

**OllamaSharpの場合**: OllamaSharpクライアントは`IChatClient`をネイティブに実装しているため、追加のアダプタは不要である。

**OpenAIの場合**: OpenAIクライアントは`IChatClient`を直接実装していないため、`Microsoft.Extensions.AI.OpenAI`パッケージのアダプタ拡張メソッドを使用する。

```csharp
using Microsoft.Extensions.AI;

// OpenAI クライアントを IChatClient に変換
IChatClient client = new OpenAIClient(apiKey)
    .GetChatClient("o3-mini")
    .AsIChatClient();
```

この設計により、プロバイダーの切り替えはクライアント生成部分の変更のみで完了する。ビジネスロジック側のコードは`IChatClient`に対してプログラミングするため、変更不要である。

### ストリーミングレスポンス

`GetStreamingResponseAsync`メソッドにより、LLMからのレスポンスをチャンク単位で受信できる。

```csharp
await foreach (ChatResponseUpdate update in
    client.GetStreamingResponseAsync(messages))
{
    Console.Write(update.Text);
}
```

各チャンクは`ChatResponseUpdate`型で返される。ストリーミングはUXの向上（逐次的なテキスト表示）だけでなく、Time to First Token（TTFT）の短縮にも寄与する。

### 構造化出力（Structured Output）

Likness氏のブログで紹介されている構造化出力機能は、MEAIの中でも注目度が高い機能の一つである。従来のOpenAI SDKでは、JSON Schemaの定義と`ChatCompletionOptions`への手動設定が必要だった。

```csharp
// 従来の OpenAI SDK での構造化出力（冗長）
var options = new ChatCompletionOptions
{
    ResponseFormat = ChatResponseFormat.CreateJsonSchemaFormat(
        "family",
        BinaryData.FromString(jsonSchema),
        jsonSchemaIsStrict: true)
};
```

MEAIでは、C#の型をジェネリックパラメータとして渡すだけで、スキーマ生成・パース・デシリアライゼーションが自動化される。

```csharp
// MEAI での構造化出力（簡潔）
public record Family(List<string> Parents, List<string> Children);

Family result = await client.GetResponseAsync<Family>(
    "Generate a sample family with 2 parents and 3 children");
// result.Parents, result.Children に型安全にアクセス可能
```

ブログ記事では`Family`型（`Parents`と`Children`リスト）を例として、アダプタ層がJSONスキーマ生成・レスポンスパース・デシリアライゼーションを一括処理する様子が示されている。

**制約**: 構造化出力のサポート状況はプロバイダーに依存する。すべてのLLMプロバイダーがJSON Schema準拠の出力をサポートしているわけではない点に注意が必要である。

### ミドルウェアパイプライン（ChatClientBuilder）

`ChatClientBuilder`はASP.NETのミドルウェアパイプラインと同じ`Use*`パターンを採用している。

```csharp
IChatClient pipeline = new ChatClientBuilder(innerClient)
    .UseLogging(loggerFactory)
    .UseOpenTelemetry(configure: options =>
        options.EnableSensitiveData = sensitiveData)
    .Build();
```

ブログ記事では以下のミドルウェアが紹介されている。

| ミドルウェア | 機能 |
|-------------|------|
| `UseLogging` | リクエスト/レスポンスのログ記録 |
| `UseOpenTelemetry` | 分散トレーシング・メトリクス収集 |
| キャッシュ | レスポンスのキャッシュ（DistributedCacheミドルウェア） |
| コンテンツフィルタ | 有害コンテンツのブロック |
| スロットリング | リクエスト制限 |

OpenTelemetryミドルウェアを使用すると、Application InsightsやAspireダッシュボードでLLMとのやり取りを可視化できる。Aspireダッシュボードでは、LLMインタラクションに「sparkles」マーカーが付与されるとブログで述べられている。

### コンテンツ型階層（AIContent）

MEAIでは、すべてのコンテンツ型が`AIContent`基底クラスから派生する統一的な型階層を持つ。

```mermaid
classDiagram
    AIContent <|-- TextContent
    AIContent <|-- ErrorContent
    AIContent <|-- FunctionCallContent
    AIContent <|-- DataContent
    AIContent <|-- UriContent
    AIContent <|-- HostedFileContent
    AIContent <|-- UserInputRequestContent
    UserInputRequestContent <|-- FunctionApprovalRequestContent
    UserInputRequestContent <|-- FunctionApprovalResponseContent
```

**マルチモーダル対応**: `DataContent`は任意のメディアタイプをバイト配列とメディアタイプ文字列で保持する。画像入力の例がブログで示されている。

```csharp
// 画像を含むマルチモーダルリクエスト
var message = new ChatMessage(ChatRole.User, new AIContent[]
{
    new DataContent(
        File.ReadAllBytes("photo.jpg"),
        "image/jpeg"),
    new TextContent("この画像を分析してください")
});

public record ImageAnalysis(string Description, List<string> Tags);

ImageAnalysis analysis = await client.GetResponseAsync<ImageAnalysis>(
    new[] { message });
```

構造化出力とマルチモーダル入力を組み合わせることで、画像解析結果を型安全に取得できる。

### ChatOptionsとUsageDetails

`ChatOptions`クラスでは、Temperature、最大トークン数などのパラメータを設定する。ブログ記事によると、低いTemperatureは分類・要約タスクに、高いTemperatureはブレインストーミングに適している。

各レスポンスには`UsageDetails`インスタンスが含まれ、入力・出力トークン数を追跡できる。これはコスト管理に不可欠な機能である。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

.NET + MEAIアプリケーションをAWS上にデプロイする場合、トラフィック量に応じて3つの構成を検討できる。

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト概算 | 主要サービス |
|------|--------------|---------|--------------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $50-150 | Lambda (.NET 8) + Bedrock + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $300-800 | Lambda + ECS Fargate (.NET) + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $2,000-5,000 | EKS (.NET) + Karpenter + EC2 Spot |

**Small構成の詳細**（月額$50-150）:
- **Lambda** (.NET 8 AOT): 1GB RAM, 60秒タイムアウト ($20/月)
- **Amazon Bedrock**: Claude 3.5 Haiku, Prompt Caching有効 ($80/月)
- **DynamoDB**: On-Demand、プロンプトキャッシュ用 ($10/月)
- **API Gateway**: REST API ($5/月)
- **CloudWatch**: 基本監視 ($5/月)

**Medium構成の詳細**（月額$300-800）: ECS Fargate (.NET 8) × 2タスク ($120/月) + Lambda ($50/月) + Bedrock Sonnet + Batch API ($400/月) + ElastiCache Redis ($15/月) + ALB ($20/月)

**Large構成の詳細**（月額$2,000-5,000）: EKS ($72/月) + EC2 Spot g5.xlarge × 2-4台 ($800/月) + Karpenter自動スケーリング + Bedrock Batch 50%割引 ($2,000/月) + CloudWatch + X-Ray ($100/月)

**コスト削減テクニック**: Spot Instances（最大90%削減）、Reserved Instances（72%削減）、Bedrock Batch API（50%割引）、Prompt Caching（30-90%削減）

**注意**: 上記は2026年12月時点のAWS東京リージョン概算値。最新料金は[AWS料金計算ツール](https://calculator.aws/)で確認のこと。

### Terraformインフラコード

**Small構成（Serverless）: Lambda (.NET 8) + Bedrock + DynamoDB**

```hcl
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "meai-vpc"
  cidr = "10.0.0.0/16"
  azs  = ["ap-northeast-1a", "ap-northeast-1c"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]

  enable_nat_gateway   = false
  enable_dns_hostnames = true
}

resource "aws_iam_role" "lambda_meai" {
  name = "lambda-meai-role"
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
  role = aws_iam_role.lambda_meai.id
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
  function_name = "meai-dotnet-handler"
  role          = aws_iam_role.lambda_meai.arn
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
  name         = "meai-response-cache"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "cache_key"

  attribute {
    name = "cache_key"
    type = "S"
  }

  ttl {
    attribute_name = "expire_at"
    enabled        = true
  }
}

resource "aws_cloudwatch_metric_alarm" "lambda_cost" {
  alarm_name          = "meai-lambda-cost-spike"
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

### セキュリティベストプラクティス

- **IAM**: 最小権限の原則。Bedrock InvokeModelのみ許可、モデルARNをリソースレベルで制限
- **ネットワーク**: 本番ではパブリックアクセスを無効化し、VPN/Direct Connect経由に変更
- **シークレット**: API KeyはSecrets Managerに格納、環境変数へのハードコード禁止
- **暗号化**: S3/DynamoDB/EBSはKMS暗号化、転送中はTLS 1.2以上必須
- **監査**: CloudTrail全リージョン有効化、GuardDuty脅威検知有効化

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:

```sql
-- IChatClient呼び出しのレイテンシ分析
fields @timestamp, provider, model_id, duration_ms, token_count
| stats pct(duration_ms, 95) as p95, pct(duration_ms, 99) as p99 by bin(5m)

-- トークン使用量の異常検知
fields @timestamp, input_tokens, output_tokens
| stats sum(input_tokens + output_tokens) as total_tokens by bin(1h)
| filter total_tokens > 100000
```

**OpenTelemetryとの連携**: MEAIの`UseOpenTelemetry`ミドルウェアが出力するトレースをX-Rayに転送することで、LLM呼び出しの分散トレーシングが可能になる。Application InsightsやAspireダッシュボードでの可視化も選択肢となる。

### コスト最適化チェックリスト

**アーキテクチャ選択**:
- [ ] ~100 req/日 → Lambda + Bedrock（Serverless）$50-150/月
- [ ] ~1,000 req/日 → ECS Fargate + Bedrock（Hybrid）$300-800/月
- [ ] 10,000+ req/日 → EKS + Spot（Container）$2,000-5,000/月

**リソース最適化**:
- [ ] Spot Instances優先（最大90%削減）、Reserved Instances（72%削減）
- [ ] Lambda: .NET 8 AOTで起動時間短縮、メモリサイズ最適化
- [ ] ECS/EKS: 夜間・休日のスケールダウン

**LLMコスト削減**:
- [ ] Bedrock Batch API（50%割引）、Prompt Caching（30-90%削減）
- [ ] モデル選択ロジック: 簡易タスクにHaiku、複雑タスクにSonnet
- [ ] ChatOptionsのmax_tokens設定で過剰生成防止

**監視・アラート**:
- [ ] AWS Budgets月額予算、CloudWatchトークン監視、Cost Anomaly Detection
- [ ] タグ戦略: 環境別（dev/staging/prod）でコスト可視化

## パフォーマンス最適化（Performance）

MEAIのミドルウェアパイプラインは、各リクエストに対してデリゲートチェーンを通過させる。このオーバーヘッドについて、Zenn記事では「各リクエストあたり数マイクロ秒の範囲」と述べられている。LLM API呼び出し自体が数百ミリ秒〜数秒かかることを考えると、ミドルウェアのオーバーヘッドは無視できるレベルである。

**パフォーマンス最適化のポイント**:

- **DistributedCacheミドルウェア**: 同一プロンプトへのレスポンスをRedis/DynamoDBにキャッシュすることで、LLM API呼び出しを削減
- **ストリーミング活用**: `GetStreamingResponseAsync`でTTFTを短縮。ユーザー体感のレスポンス時間を改善
- **構造化出力**: 型パラメータによる自動スキーマ生成は、手動でのJSONパース・バリデーションより安全かつ効率的
- **.NET 8 AOT**: Lambda環境ではAhead-of-Timeコンパイルにより起動時間を短縮

**測定指標**: TTFT（初回トークン到達時間）、総レスポンス時間、トークン使用量（`UsageDetails`で追跡）、キャッシュヒット率

## 運用での学び（Production Lessons）

`IChatClient`による抽象化はプロバイダー切り替えを容易にするが、実運用では注意が必要である。すべてのプロバイダーが構造化出力やfunction callingをサポートしているわけではなく（Ollamaでは`llama3.1`以降が必要）、同じプロンプトでも出力品質やレート制限、トークン単価がプロバイダー間で異なる。切り替え時にはプロンプトの再調整やスロットリング設定が必要になる場合がある。

### ミドルウェア順序の重要性

`ChatClientBuilder`の`Use*`呼び出し順序はパイプラインの実行順序を決定する。ブログ記事では直接言及されていないが、Zenn記事で詳しく解説されている通り、キャッシュをテレメトリの前に配置すると、キャッシュヒット時にはテレメトリにリクエストが記録されない。このため、監視要件に応じたミドルウェア順序の設計が重要である。

### OpenTelemetry連携の実践

ブログ記事によると、`UseOpenTelemetry`ミドルウェアには`EnableSensitiveData`オプションがある。本番環境ではプロンプト内容がトレースに含まれないよう`false`に設定すべきである。ユーザーの入力がログやトレースに記録されると、プライバシーやセキュリティのリスクが生じる。

## 学術研究との関連（Academic Connection）

MEAIの設計パターンは、ソフトウェアエンジニアリング分野のいくつかの研究テーマと関連している。

- **ミドルウェアパターン**: Guranらの"Towards a Middleware for Large Language Models"（arXiv:2411.14513, 2024）では、LLMアプリケーションにおけるミドルウェアの必要性が論じられている。MEAIの`ChatClientBuilder`は、この論文が提案するミドルウェアアーキテクチャの.NETにおける具体的な実装例と見なせる
- **プロバイダー抽象化**: Dingらの"Unified Tool Integration for LLMs"（arXiv:2508.02979, 2025）では、プロトコル非依存のツール統合アプローチが提案されている。MEAIの`IChatClient`は同様のプロバイダー非依存の思想を.NETの型システムで実現している
- **エージェントオーケストレーション**: Romanらの"Orchestral AI"（arXiv:2601.02577, 2026）では、複数LLMプロバイダーを統一的に扱うフレームワークが提案されている。MEAIはこのアプローチを.NETの依存性注入コンテナと組み合わせている

## まとめと実践への示唆

Likness氏のブログ記事は、.NET AIエコシステムの全体像を初めて公式に体系化した重要な記事である。4つのビルディングブロック（MEAI、VectorData、Agent Framework、MCP）という階層構造を明示し、MEAIが基盤レイヤーとして他のすべてのコンポーネントに統一的なLLMアクセスを提供する設計を示した。

**実務への示唆**:
- 新規.NET AIプロジェクトでは`IChatClient`を最初から採用し、プロバイダー依存を排除する
- `ChatClientBuilder`でキャッシュ・テレメトリ・ログを宣言的に追加し、ビジネスロジックをクリーンに保つ
- 構造化出力（`GetResponseAsync<T>`）を活用して、LLMレスポンスの型安全性を確保する

**制約と未解決の課題**:
- 本記事はシリーズ第1回であり、VectorData・Agent Framework・MCPとの統合パターンは後続記事で解説される
- MEAIはステートレス設計が基本であり、会話履歴の管理はアプリケーション側の責任
- すべてのプロバイダーがMEAIの全機能（構造化出力、function calling等）をサポートしているわけではない

## 参考文献

- **Blog URL**: [.NET AI Essentials — The Core Building Blocks Explained](https://devblogs.microsoft.com/dotnet/dotnet-ai-essentials-the-core-building-blocks-explained/)
- **Microsoft Learn**: [Microsoft.Extensions.AI 公式ドキュメント](https://learn.microsoft.com/dotnet/ai/microsoft-extensions-ai)
- **NuGet**: [Microsoft.Extensions.AI.OpenAI](https://www.nuget.org/packages/Microsoft.Extensions.AI.OpenAI)
- **GitHub**: [dotnet/ai-samples](https://github.com/dotnet/ai-samples)
- **Related Zenn article**: [Semantic Kernel×Microsoft.Extensions.AIでプロバイダー非依存AIアプリを構築する](https://zenn.dev/0h_n0/articles/7528f90d76fbc3)
