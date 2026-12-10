---
layout: post
title: "LangSmith Engine v2: Red TeamingとFix Validationによるエージェントデバッグ自動化"
description: "LangSmith Engine v2の公式発表ブログを解説。Red Teaming、Fix Validation、効率性検出などの新機能とIssueBenchでの検出精度改善を紹介"
categories: [blog, tech_blog]
tags: [langsmith, langchain, agent, observability, debugging, red-teaming, python]
date: 2026-12-11 10:00:00 +0900
source_type: tech_blog
source_domain: langchain.com
source_url: https://www.langchain.com/blog/langsmith-engine-v2-redteam
zenn_article: 80106d99e17834
zenn_url: https://zenn.dev/0h_n0/articles/80106d99e17834
math: true
mermaid: true
target_audience: "修士学生レベル"
---

本記事は [https://www.langchain.com/blog/langsmith-engine-v2-redteam](https://www.langchain.com/blog/langsmith-engine-v2-redteam) の解説記事です。

## ブログ概要（Summary）

LangChainチームは2026年9月24日、LangSmith Engine v2の公式発表ブログを公開した。Engine v2はLLMエージェントの本番トレースを継続的に分析し、障害の検出から修正提案・検証までを自動化するプラットフォーム内エージェントである。v2では**Red Teaming**（本番到達前の脆弱性検出）、**Fix Validation**（修正案の自動検証）、**効率性・トレンド検出**（非効率なツール呼び出しやエラー率の推移検知）が新機能として追加された。公式ブログによると、Engineは2026年5月のパブリックベータ開始以来、7,000万件以上のトレースを分析し、数万件の障害を診断したとされる。

この記事は [Zenn記事: LangSmith Engine v2で本番エージェントの障害検出から修正PR生成までを自動化する](https://zenn.dev/0h_n0/articles/80106d99e17834) の深掘りです。

## 情報源

- **種別**: 企業テックブログ
- **URL**: [https://www.langchain.com/blog/langsmith-engine-v2-redteam](https://www.langchain.com/blog/langsmith-engine-v2-redteam)
- **組織**: LangChain Inc.
- **著者**: Ben Tannyhill, Trammell Saltzgaber
- **発表日**: 2026年9月24日

## 技術的背景（Technical Background）

LLMエージェントの本番運用において、障害の検出と修正は大きな課題である。従来のソフトウェアモニタリングでは、エラーログやHTTPステータスコードによる検出が主流だが、LLMエージェントの障害は「ステータス200を返しているが回答が間違っている」「ツールを誤った順序で呼び出している」「ユーザーの質問を回避している」など、従来の監視手法では捉えにくいものが多い。

LangSmithはLangChainが提供するLLMOpsプラットフォームであり、トレーシング、評価、プロンプト管理などの機能を提供している。Engine v1は2026年5月にパブリックベータとしてリリースされ、トレースの自動分析と障害検出を行っていた。しかし、v1では診断テキストの提示に留まり、修正コードの自動生成や事前検証は行われなかった。

学術的には、LLMエージェントのトレースベースデバッグに関する研究（TRAIL: arXiv 2505.08638など）が進んでおり、エージェント障害の体系的な分類とローカライゼーションが試みられている。Engine v2はこうした学術的知見を商用製品として実装した位置づけにある。

## Engine v2の新機能アーキテクチャ（Architecture）

### 全体データフロー

LangChainチームが発表したEngine v2のワークフローは以下の通りである。

```mermaid
flowchart LR
    A[本番トレース] --> B[Engine v2 分析]
    B --> C{障害検出}
    C -->|検出| D[Issue Queue]
    C -->|正常| A
    D --> E[自動診断]
    E --> F[修正提案生成]
    F --> G[Fix Validation]
    G -->|Pass| H[人間レビュー]
    G -->|Fail| F
    H --> I[PR作成・マージ]
```

Engine v2はプラットフォーム内エージェントとして動作し、接続されたトレーシングプロジェクトを定期的にスキャンする。公式ドキュメントによると、スキャン間隔は6時間ごとである。検出された障害はIssue Queueに集約され、根本原因の診断、修正コードの提案、検証結果が付与される。

### Red Teaming（Private Beta）

Red Teamingは、本番で発生する前に脆弱性を検出するプロアクティブな手法である。LangChainチームの発表によると、以下のプロセスで動作する。

1. **コンテキスト推論**: 本番トレースとリポジトリコードを分析し、エージェントの目的と振る舞いを推定する
2. **攻撃シナリオ生成**: 推定された振る舞いに基づき、ハルシネーションやシステムプロンプト違反を引き起こすテストケースを合成する
3. **テスト実行**: 合成リクエストをエージェントに対して実行する
4. **Issue報告**: 実際に脆弱性が確認されたケースのみをIssue Queueに報告する

Red Teamingは2026年12月時点でPrivate Betaであり、LangSmith Deploymentを利用している既存ユーザーがアプリケーションベースで利用申請可能とされている。

**制約と注意点**: Red Teamingは合成リクエストをエージェントに送信するため、必ずステージング環境で実行する必要がある。本番環境で実行した場合、ユーザーに影響が及ぶ可能性がある。

### 効率性・トレンド検出

v2では従来の障害検出に加え、以下の「見つけにくい問題」の検出機能が追加された。

**非効率な軌跡の検出**: エージェントのトレースを分析し、誤ったツール呼び出しや冗長な繰り返し処理を特定する。検出時にはより効率的な代替アプローチが提案される。

**パフォーマンストレンドの追跡**: エラー率、レイテンシ、コストの時系列推移を追跡し、悪化傾向を検出する。これにより、個別のトレースでは見えない段階的な劣化パターンを捉えることができる。

### Fix Validation（Private Beta）

Fix Validationは、Engine v2が生成した修正案を人間のレビュー前に自動検証する機能である。LangChainチームの発表によると、以下のプロセスで動作する。

1. **障害再現**: 障害を引き起こした入力をLangSmith Deployment上のエージェントに対して再実行する
2. **修正適用**: コードまたはプロンプトの修正案を適用する
3. **検証実行**: 同じ入力に対して修正後のエージェントを実行し、結果を評価する
4. **反復改善**: 検証が失敗した場合、修正案を調整して再試行する
5. **人間レビューへの提出**: 検証に合格した修正案のみがレビューキューに表示される

Fix Validationの重要な点は、LangSmith Deployment上でのエージェント実行が前提である点である。セルフホスト環境やDeploymentを使用していない場合は利用できない。

## ベンチマーク結果

LangChainチームは、Engine v2の性能を2つの内部ベンチマークで報告している。

### IssueBenchによる検出精度

IssueBenchは障害検出精度を測定するベンチマークである。公式ブログ（2026年8月公開の"New in LangSmith Engine: >2x Better Issue Detection"）によると、Engine v2はv1と比較して**検出精度が2倍以上に改善**されたとされる。

具体的な数値（精度・再現率・F1スコアなど）は公開されていないため、改善の内訳は不明である。IssueBenchの構成やデータセットの詳細も非公開である。

### Terminal-Benchによる修正効果

Terminal-Benchは修正提案の有効性を測定するベンチマークである。同ブログによると、修正の有効性が**25%改善**されたとされる。

これらのベンチマークはLangChainの内部評価であり、第三者による検証は行われていない点に留意する必要がある。

## Issue Queueの運用設計

### Issue構造

各Issueには以下の情報が付与される。

| フィールド | 説明 | 値の例 |
|-----------|------|--------|
| Severity | 重要度 | High / Medium / Low |
| Status | 対応状態 | Open / Done / Dismissed |
| Category | 障害カテゴリ | Code Defect, Poor Tool Use, Task Evasion |
| Evidence | 根拠トレース | 該当トレースへのリンク群 |
| Diagnosis | 診断結果 | 根本原因の分析テキスト |
| Fix | 修正提案 | 修正コードまたはPR |

### 外部ツール連携

Engine v2のIssueは以下の外部ツールと連携可能である。

| 連携先 | 操作 | 備考 |
|--------|------|------|
| GitHub | PR作成 | 修正コードの自動PR生成 |
| GitLab | Merge Request | ワークスペース管理者のトークンで実行 |
| Linear | チケット作成 | Linearのクローズ操作がLangSmith側に同期 |
| Slack | 通知 | リアルタイムアラート |
| Jira | チケット作成 | エンタープライズ向け |
| Webhook | カスタム | 独自ワークフロー統合 |

### Engineの学習機能

ブログでは詳細に触れられていないが、公式ドキュメントによるとEngine v2はユーザーの操作（Issueのクローズ、Severity変更、「Incorrectly Flagged」マークなど）から学習する。繰り返し却下されたカテゴリのSeverityは自動的に下がる仕組みだが、Low以下には下がらない。

## LSUベースのコスト管理

Engine v2の課金はLSU（LangChain Standard Units）ベースである。コスト管理において以下の設定が可能とされる。

- **組織単位の上限**: Settings → Billing and Usage → Usage limitsから設定可能
- **Agent Environment個別上限**: 環境ごとに独立した上限を設定可能
- **分析レベル**: Reduced / Standard / Expandedの3段階で制御

分析レベルごとのトレードオフは以下の通りである。

| レベル | LSU消費 | 検出精度 | 推奨場面 |
|--------|---------|---------|---------|
| Reduced | 低 | 基本的な障害のみ | コスト重視、低トラフィック |
| Standard | 中 | バランス型 | 一般的な本番環境 |
| Expanded | 高 | 高密度分析 | 高信頼性要件 |

## 利用可能プランと制約

LangChainチームの発表によると、Engine v2の利用可能性は以下の通りである（2026年12月時点）。

| 環境 | Engine v2基本機能 | Red Teaming | Fix Validation |
|------|------------------|-------------|----------------|
| SaaS Plus | 利用可能 | Private Beta | Private Beta |
| SaaS Enterprise | 利用可能 | Private Beta | Private Beta |
| Self-Hosted | 段階的リリース中 | 非対応 | 非対応 |

ロードマップとして、次回のセルフホストリリースでBYOK（Bring Your Own Key）が提供される予定とされている。BYOKでは、推論にユーザー自身のモデルAPIキーを使用し、トレースデータがVPC内に留まる構成が実現される。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

LangSmith Engine v2を活用したエージェント監視基盤をAWSで構築する場合のパターンを示す。Engine v2自体はLangSmith Cloud（SaaS）の機能であるため、AWS側にはトレース送信元のエージェント基盤とアラート受信の仕組みを構築する。

**トラフィック量別の推奨構成**:

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト | 主要サービス |
|------|--------------|---------|-----------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $50-150 | Lambda + Bedrock + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $300-800 | Lambda + ECS Fargate + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $2,000-5,000 | EKS + Karpenter + EC2 Spot |

**Small構成の詳細**（月額$50-150）:
- **Lambda**: 1GB RAM, 60秒タイムアウト ($20/月)
- **Bedrock**: Claude 3.5 Haiku, Prompt Caching有効 ($80/月)
- **DynamoDB**: On-Demand ($10/月)
- **CloudWatch**: 基本監視 ($5/月)
- **API Gateway**: REST API ($5/月)

**Medium構成の詳細**（月額$300-800）:
- **Lambda**: イベント処理用 ($50/月)
- **ECS Fargate**: 0.5 vCPU, 1GB RAM x 2タスク ($120/月)
- **Bedrock**: Claude 3.5 Sonnet, Batch API活用 ($400/月)
- **ElastiCache Redis**: cache.t3.micro ($15/月)
- **ALB**: Application Load Balancer ($20/月)

**Large構成の詳細**（月額$2,000-5,000）:
- **EKS**: コントロールプレーン ($72/月)
- **EC2 Spot**: g5.xlarge x 2-4台 (平均$800/月)
- **Karpenter**: 自動スケーリング（追加コストなし）
- **Bedrock Batch**: 50%割引活用 ($2,000/月)
- **CloudWatch + X-Ray**: 詳細監視 ($100/月)

**コスト試算の注意事項**: 上記は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値です。実際のコストはトラフィックパターン、リージョン、バースト使用量により変動します。最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認してください。

### Terraformインフラコード

**Small構成（Serverless）: Lambda + Bedrock + DynamoDB**

```hcl
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "agent-monitor-vpc"
  cidr = "10.0.0.0/16"
  azs  = ["ap-northeast-1a", "ap-northeast-1c"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]

  enable_nat_gateway   = false
  enable_dns_hostnames = true
}

resource "aws_iam_role" "lambda_bedrock" {
  name = "lambda-bedrock-role"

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

resource "aws_lambda_function" "agent_handler" {
  filename      = "lambda.zip"
  function_name = "agent-langsmith-handler"
  role          = aws_iam_role.lambda_bedrock.arn
  handler       = "index.handler"
  runtime       = "python3.12"
  timeout       = 60
  memory_size   = 1024

  environment {
    variables = {
      LANGSMITH_API_KEY       = data.aws_secretsmanager_secret_version.langsmith.secret_string
      LANGSMITH_TRACING       = "true"
      LANGSMITH_AGENT_ID      = "support-agent"
      LANGSMITH_AGENT_ENVIRONMENT = "production"
      BEDROCK_MODEL_ID        = "anthropic.claude-3-5-haiku-20241022-v1:0"
      DYNAMODB_TABLE          = aws_dynamodb_table.cache.name
    }
  }
}

resource "aws_dynamodb_table" "cache" {
  name         = "agent-trace-cache"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "trace_id"

  attribute {
    name = "trace_id"
    type = "S"
  }

  ttl {
    attribute_name = "expire_at"
    enabled        = true
  }
}

resource "aws_cloudwatch_metric_alarm" "lambda_errors" {
  alarm_name          = "agent-lambda-errors"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "Errors"
  namespace           = "AWS/Lambda"
  period              = 300
  statistic           = "Sum"
  threshold           = 5
  alarm_description   = "Lambda error count exceeded threshold"
  dimensions = {
    FunctionName = aws_lambda_function.agent_handler.function_name
  }
}
```

**Large構成（Container）**: `terraform-aws-modules/eks/aws ~> 20.0`でEKS 1.31クラスタを構築し、Karpenter v1 NodePoolでSpot Instances（g5.xlarge/g5.2xlarge）を自動プロビジョニングする。`consolidationPolicy: WhenEmpty`でアイドル30秒後にスケールダウン。AWS Budgetsで月額$5,000上限・80%警告アラートを設定する。

### セキュリティベストプラクティス

**本番環境での推奨設定**:

1. **ネットワークセキュリティ**: EKSは`cluster_endpoint_public_access = false`に設定し、VPN/Direct Connect経由でアクセス。Lambda はVPC内配置。セキュリティグループは443ポートのみ開放。
2. **認証・認可**: IAMロールは最小権限の原則。MFA必須。KubernetesではIRSA（IAM Roles for Service Accounts）を使用。
3. **シークレット管理**: LangSmith APIキーはAWS Secrets Manager経由で注入。環境変数へのハードコード禁止。ローテーション90日ごと推奨。
4. **監査**: CloudTrail全リージョン有効化。AWS Config有効化。GuardDuty有効化。
5. **データ保護**: TLS 1.2以上必須。S3/DynamoDB/EBSはKMS暗号化。

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:

```sql
-- LangSmithトレース送信のエラー検知
fields @timestamp, @message
| filter @message like /langsmith/ and @message like /error/
| stats count() as error_count by bin(1h)
| filter error_count > 10

-- エージェントレイテンシ P95/P99
fields @timestamp, duration_ms
| stats pct(duration_ms, 95) as p95, pct(duration_ms, 99) as p99 by bin(5m)
```

**CloudWatch アラーム**: トレース送信エラー数（閾値: 5分間に10件超過）とBedrockトークンスパイク（閾値: 1時間に50万トークン超過）を設定し、SNSトピック経由でSlackに通知する構成が推奨される。

**X-Ray トレーシング**: `aws_xray_sdk`の`patch_all()`でboto3を自動計装し、`@xray_recorder.capture`デコレータでエージェント推論のアノテーション（agent_id、入出力長）を記録する。

**Cost Explorer**: 日次でサービス別コストを取得し、$100/日超過時にSNS通知を発火させる。`ce.get_cost_and_usage`でBedrock、Lambda、EKSのコストを個別に追跡する。

### コスト最適化チェックリスト

**アーキテクチャ選択**:
- [ ] ~100 req/日 → Lambda + Bedrock (Serverless) - $50-150/月
- [ ] ~1,000 req/日 → ECS Fargate + Bedrock (Hybrid) - $300-800/月
- [ ] 10,000+ req/日 → EKS + Spot Instances (Container) - $2,000-5,000/月

**リソース最適化**:
- [ ] EC2: Spot Instances優先（Karpenter自動管理で最大90%削減）
- [ ] Reserved Instances: 1年コミットで最大72%削減
- [ ] Savings Plans: Compute Savings Plans検討
- [ ] Lambda: メモリサイズ最適化（CloudWatch Lambda Insights分析）
- [ ] ECS/EKS: アイドルタイムのスケールダウン（夜間0台）

**LLMコスト削減**:
- [ ] Bedrock Batch API: 50%割引（非リアルタイム処理）
- [ ] Prompt Caching: 30-90%削減（システムプロンプト固定部分）
- [ ] モデル選択ロジック: 簡易タスクにHaiku ($0.25/MTok)、複雑タスクにSonnet ($3/MTok)
- [ ] max_tokens設定: 過剰生成防止

**LangSmith固有のコスト最適化**:
- [ ] Engine分析レベル: Reducedから開始し必要に応じてStandardへ
- [ ] 環境別制御: 開発環境ではEngine無効化
- [ ] Agent Environment単位のLSU上限設定
- [ ] トレースサンプリング率の調整（LANGSMITH_TRACING_SAMPLING_RATE）

**監視・アラート**:
- [ ] AWS Budgets: 月額予算設定（80%で警告、100%でアラート）
- [ ] CloudWatch アラーム: トレース送信エラー・トークンスパイク検知
- [ ] Cost Anomaly Detection: 自動異常検知（機械学習ベース）
- [ ] 日次コストレポート: SNS/Slackへ自動送信

**リソース管理**:
- [ ] 未使用リソース削除: Trusted Advisor活用
- [ ] タグ戦略: 環境別（dev/staging/prod）でコスト可視化
- [ ] 開発環境: 夜間自動停止

## パフォーマンス最適化（Performance）

LangChainチームはEngine v2固有のパフォーマンス指標を公式に公開していないが、ブログの記述および関連ドキュメントから以下が推測される。

**スキャン間隔**: 公式ドキュメントによると、Engineは接続されたトレーシングプロジェクトを6時間ごとにスキャンする。リアルタイム検出ではなくバッチ処理型であるため、障害発生から検出までに最大6時間のラグが発生する可能性がある。

**トレース分析コスト**: LSU消費量はトレース数、LLM呼び出し回数、接続リポジトリのサイズに依存する。公式では典型的な消費量として1,000-2,500 LSU/月が例示されている。

**Fix Validationのオーバーヘッド**: 修正案の検証にはLangSmith Deployment上でのエージェント再実行が必要であり、追加のLLM呼び出しとLSU消費が発生する。重要度の高いIssueに限定して利用することが推奨される。

## 運用での学び（Production Lessons）

公式ブログおよび関連資料から、以下の運用上の知見が示されている。

**トレース品質の重要性**: Engine v2の分析精度は送信されるトレースの品質に依存する。`@traceable`デコレータの`run_type`を正しく設定し、Agent Addressingを適切に構成することが重要である。

**サンプリング率のバランス**: トレースサンプリング率を下げすぎると、Engine v2が障害パターンを検出するために十分なデータが集まらない。コスト最適化とのバランスが必要である。

**CLIとUIの用語不一致**: CLIのステータス値とUI上のステータスは名称が異なる。CLI自動化を構築する場合はUIの挙動と照合して確認が必要である。

**漸進的導入**: 分析レベルをReducedから開始し、Issue Boardの検出結果を1-2週間モニタリングした上で、必要に応じて引き上げるアプローチが推奨される。

## 学術研究との関連（Academic Connection）

Engine v2が解決しようとする課題は、学術分野でも活発に研究されている。

**TRAIL（arXiv 2505.08638）**: Patronus AIが発表したトレースベースのエージェントデバッグベンチマーク。148のトレース（1,987スパン）で構成され、現行のLLMによるトレースデバッグの精度が低いこと（最高でGemini-2.5-Proの11%程度）を示した。Engine v2はこの課題に商用製品として取り組んでいる。

**DoVer（arXiv 2512.06749）**: Microsoftが発表した介入駆動型自動デバッグフレームワーク。ログベースの帰属分析の限界を指摘し、実際に介入を実行して仮説を検証するアプローチを提案した。Engine v2のFix Validationと類似の発想を学術的に体系化したものといえる。

**RepairAgent（arXiv 2403.17134）**: 自律的なLLMベースのプログラム修復エージェント。14のツールと状態機械を組み合わせ、Defects4Jで164件のバグ修正に成功した。

## まとめと実践への示唆

LangSmith Engine v2は、LLMエージェントの本番運用における「検出→診断→修正→検証」のサイクルを自動化する商用ツールである。Red Teaming、Fix Validation、効率性検出の新機能によりv1から機能拡張が実現されている。ただし両機能は2026年12月時点でPrivate Betaであり、セルフホスト環境では利用できない。ベンチマークはLangChainの内部評価であり第三者検証は行われていない。

## 参考文献

- **Blog URL**: [LangSmith Engine v2: Red teaming and automated testing](https://www.langchain.com/blog/langsmith-engine-v2-redteam)
- **Related Blog**: [New in LangSmith Engine: >2x Better Issue Detection](https://langchain.com/blog/new-in-langsmith-engine-2x-better-issue-detection)
- **Engine Docs**: [LangSmith Engine Overview](https://docs.langchain.com/langsmith/engine-overview)
- **Pricing**: [LangSmith Pricing](https://www.langchain.com/pricing?product=langsmith)
- **Related Paper**: [TRAIL: Trace Reasoning and Agentic Issue Localization (arXiv 2505.08638)](https://arxiv.org/abs/2505.08638)
- **Related Paper**: [DoVer: Intervention-Driven Auto Debugging (arXiv 2512.06749)](https://arxiv.org/abs/2512.06749)
- **Related Zenn article**: [LangSmith Engine v2で本番エージェントの障害検出から修正PR生成までを自動化する](https://zenn.dev/0h_n0/articles/80106d99e17834)
