---
layout: post
title: "NVIDIAが示すエージェントワークフローのサンドボックス化と実行リスク管理の実践ガイド"
description: "NVIDIA AIレッドチームによるエージェントワークフローのサンドボックス化、コード実行リスク管理、ツール呼び出し安全性の実践的ガイドライン"
categories: [blog, tech_blog]
tags: [LLM, security, sandboxing, agent, NVIDIA]
date: 2026-12-18 13:00:00 +0900
source_type: tech_blog
source_domain: developer.nvidia.com
source_url: https://developer.nvidia.com/blog/practical-security-guidance-for-sandboxing-agentic-workflows-and-managing-execution-risk/
zenn_article: e04c61eccf6d93
zenn_url: https://zenn.dev/0h_n0/articles/e04c61eccf6d93
math: true
mermaid: true
target_audience: "修士学生レベル"
---

## ブログ概要（Summary）

本記事は [Practical Security Guidance for Sandboxing Agentic Workflows and Managing Execution Risk](https://developer.nvidia.com/blog/practical-security-guidance-for-sandboxing-agentic-workflows-and-managing-execution-risk/) の解説記事です。

NVIDIA AIレッドチームのRich Harang氏（Distinguished Security Architect）が2026年1月30日に公開した本ブログでは、AIコーディングエージェントがユーザー権限でツールやコマンドを実行する際のセキュリティリスクと、OS レベルのサンドボックス制御による対策を体系的に整理している。ブログでは、間接プロンプトインジェクションを主要脅威として位置づけ、悪意あるリポジトリ・PRコンテンツ・設定ファイル・MCPレスポンスなどの攻撃経路を列挙した上で、必須制御（Mandatory Controls）と推奨制御（Recommended Controls）の2段階で防御アーキテクチャを構成している。

この記事は [Zenn記事: Function Callingセキュリティ実装入門：引数検証×権限制御×インジェクション対策](https://zenn.dev/0h_n0/articles/e04c61eccf6d93) の深掘りです。

## 情報源

- **種別**: 企業テックブログ（NVIDIA Developer Blog）
- **URL**: [https://developer.nvidia.com/blog/practical-security-guidance-for-sandboxing-agentic-workflows-and-managing-execution-risk/](https://developer.nvidia.com/blog/practical-security-guidance-for-sandboxing-agentic-workflows-and-managing-execution-risk/)
- **組織**: NVIDIA AIレッドチーム
- **著者**: Rich Harang（PhD in Statistics, UC Santa Barbara 2010。元Duo、Sophos AI、US Army Research Laboratory）
- **発表日**: 2026年1月30日

## 技術的背景（Technical Background）

### なぜエージェントのサンドボックス化が必要なのか

AIコーディングエージェント（Claude Code、GitHub Copilot、Cursor等）は、コマンドラインからツールをユーザーの権限で実行する。NVIDIAのブログでは、これらのエージェントを「computer-use agents」と同等のリスクを持つ存在として位置づけている。すなわち、シェルコマンドの実行、ファイルの読み書き、ネットワーク通信などを行う権限を持つため、攻撃者が間接的にこれらの操作を誘導できれば深刻な被害が生じうる。

ブログが挙げる主要な攻撃経路は以下の通りである：

| 攻撃経路 | 説明 | 具体例 |
|----------|------|--------|
| 悪意あるリポジトリ | クローン時にエージェント設定ファイルを読み込ませる | `.cursorrules`や`CLAUDE.md`に悪意ある命令を埋め込む |
| PRコンテンツ | コードレビュー時に間接インジェクションを仕掛ける | PR説明文やコメントに隠し指示を含める |
| Git履歴 | コミットメッセージやブランチ名に攻撃ペイロードを配置 | `git log`出力に命令を埋め込む |
| MCPレスポンス | Model Context Protocol経由で悪意あるデータを返す | MCPサーバーからの応答に命令を含める |

### アプリケーション層制御の限界

ブログの核心的な主張は、**アプリケーション層のツール呼び出し検査だけでは不十分**であるという点にある。エージェントのツール呼び出しを事前に検査するアプリケーション層制御は、ツールが実行されるまでは有効だが、一度サブプロセスが起動されると可視性を失う。Harang氏は、攻撃者が許可されたツール経由で間接的に制限されたツールを呼び出すことでallowlistをバイパスできると指摘している。

これはZenn記事で解説した4層防御の「第3層：権限制御」の限界を補完する視点である。Zenn記事ではアプリケーション層でのポリシーベース権限制御を実装したが、NVIDIAの主張はそれに加えてOS レベルの強制が必要だとしている。

### 学術研究との関連

NVIDIAのガイダンスは、以下の学術的背景と整合する：

- **間接プロンプトインジェクション**: Zverev et al.（arXiv:2403.06833）が示した「LLMは命令とデータを本質的に区別できない」という知見が、コード実行エージェントにも適用される
- **関数ハイジャック**: IBM Researchの研究（arXiv:2604.20994）が示したツール説明文への攻撃が、エージェント設定ファイルへの攻撃と類似の構造を持つ
- **最小権限原則**: MiniScope（arXiv:2512.11147）の機械的権限強制と、NVIDIAのOS レベル強制は同じ設計思想に基づく

## 実装アーキテクチャ（Architecture）

### 必須制御（Mandatory Controls）

NVIDIAのブログでは以下の3つを必須制御として定義している。

#### 1. ネットワーク出口制御

サンドボックスプロセスからの任意サイトへのアクセスをブロックし、接続には手動承認を要求する。

```mermaid
graph TD
    A[エージェントプロセス] --> B{HTTPプロキシ}
    B -->|allowlist一致| C[許可されたサイト]
    B -->|allowlist不一致| D[手動承認要求]
    D -->|承認| C
    D -->|拒否| E[ブロック]
    A --> F{DNS制御}
    F -->|指定リゾルバ| G[信頼されたDNS]
    F -->|その他| H[ブロック]
```

Harang氏の推奨事項：
- HTTPプロキシ、IPアドレス、またはポートで厳密なallowlistを強制する
- DNSは指定された信頼リゾルバに限定する
- デフォルトはask（確認要求）で、企業denylistはローカルユーザーがオーバーライドできない構成にする

#### 2. ワークスペース外へのファイル書き込みブロック

OS レベルでワークスペースディレクトリ外への書き込みを禁止する。

**保護対象パス（ブログで明示されたもの）**:

| パス | リスク |
|------|--------|
| `~/.zshrc`, `~/.bashrc` | シェル起動時に任意コードが実行される |
| `~/.gitconfig` | Gitフック経由でコード実行される |
| `~/.curlrc` | ネットワーク通信の設定が改ざんされる |
| `~/.local/bin` | PATHに含まれるバイナリが置き換えられる |
| `~/.ssh/` | SSH鍵が窃取・改ざんされる |
| `~/.aws/` | クラウド認証情報が窃取される |

企業ポリシーとして、これらのパスへの書き込みはユーザーの承認に関わらずブロックするべきとされている。

#### 3. エージェント設定ファイルへの書き込みブロック

以下のファイルへの書き込みを全面的に禁止する：

- Gitフック設定（`.git/hooks/`）
- stdio MCPサーバー起動コマンド
- Claude Skills スクリプト
- `.cursorrules`、`CLAUDE.md`、`copilot-instructions.md`
- ローカルallow/denylist設定

ブログでは、リポジトリにコミットされた悪意あるフック設定が、クローンした全環境に影響を与えうると警告している。エージェント設定ファイルの変更は、ユーザーの直接手動編集のみを許可するべきとされている。

### 段階的アクセス制御モデル

NVIDIAのブログでは以下の4段階の実装を推奨している：

```python
from dataclasses import dataclass
from enum import Enum
from pathlib import Path


class AccessTier(Enum):
    ENTERPRISE_DENY = "enterprise_deny"
    WORKSPACE_ALLOW = "workspace_allow"
    SPECIFIC_ALLOW = "specific_allow"
    DEFAULT_DENY = "default_deny"


@dataclass(frozen=True)
class AccessPolicy:
    tier: AccessTier
    path_pattern: str
    description: str
    user_overridable: bool


NVIDIA_RECOMMENDED_POLICIES: list[AccessPolicy] = [
    # Tier 1: 企業denylist（ユーザーオーバーライド不可）
    AccessPolicy(
        tier=AccessTier.ENTERPRISE_DENY,
        path_pattern="~/.zshrc",
        description="シェル設定ファイル",
        user_overridable=False,
    ),
    AccessPolicy(
        tier=AccessTier.ENTERPRISE_DENY,
        path_pattern="~/.gitconfig",
        description="Git設定ファイル",
        user_overridable=False,
    ),
    AccessPolicy(
        tier=AccessTier.ENTERPRISE_DENY,
        path_pattern="~/.aws/*",
        description="AWS認証情報",
        user_overridable=False,
    ),
    # Tier 2: ワークスペース内は承認不要（設定ファイル除く）
    AccessPolicy(
        tier=AccessTier.WORKSPACE_ALLOW,
        path_pattern="./src/**",
        description="ソースコード",
        user_overridable=True,
    ),
    # Tier 3: 特定操作のみallowlist
    AccessPolicy(
        tier=AccessTier.SPECIFIC_ALLOW,
        path_pattern="~/.ssh/gitlab-key",
        description="GitLab SSH鍵（読み取りのみ）",
        user_overridable=True,
    ),
    # Tier 4: その他はデフォルト拒否
    AccessPolicy(
        tier=AccessTier.DEFAULT_DENY,
        path_pattern="*",
        description="上記以外のすべてのパス",
        user_overridable=True,
    ),
]


def evaluate_access(
    target_path: str,
    policies: list[AccessPolicy],
) -> tuple[bool, str]:
    """パスに対するアクセス可否を評価する

    Args:
        target_path: アクセス対象のパス
        policies: 適用するポリシーリスト

    Returns:
        (許可/拒否, 理由) のタプル
    """
    resolved = str(Path(target_path).expanduser().resolve())
    for policy in policies:
        pattern_resolved = str(Path(policy.path_pattern).expanduser())
        if _match_pattern(resolved, pattern_resolved):
            if policy.tier == AccessTier.ENTERPRISE_DENY:
                return False, f"企業ポリシーにより拒否: {policy.description}"
            if policy.tier == AccessTier.WORKSPACE_ALLOW:
                return True, f"ワークスペース内: {policy.description}"
            if policy.tier == AccessTier.SPECIFIC_ALLOW:
                return True, f"明示的に許可: {policy.description}"
            return False, f"デフォルト拒否: 手動承認が必要"
    return False, "ポリシー未定義: デフォルト拒否"


def _match_pattern(path: str, pattern: str) -> bool:
    """簡易パターンマッチング（本番ではfnmatchやPathlib使用）"""
    if pattern.endswith("/**") or pattern.endswith("/*"):
        prefix = pattern.rstrip("/*")
        return path.startswith(prefix)
    return path == pattern or pattern == "*"
```

### 推奨制御（Recommended Controls）

必須制御に加え、ブログでは以下の推奨制御を提示している。

#### IDE全体のサンドボックス化

Harang氏は、多くのエージェントがシェルツールのみをサンドボックス化し、ファイル編集ツールや検索ツールをサンドボックス外で実行していると指摘している。推奨事項として、IDE全体と生成されたすべての関数をサンドボックス内で実行し、理想的には各ツールを個別のユーザーとして実行することが挙げられている。

#### カーネル仮想化

サンドボックスの実装方式によってセキュリティ強度が異なる。ブログでは以下の階層を示している：

| 方式 | 例 | カーネル共有 | セキュリティ強度 |
|------|----|-----------|----|
| 共有カーネルサンドボックス | macOS Seatbelt, Bubblewrap, Docker | 共有 | 中 |
| ユーザースペースカーネル | gVisor | 部分的分離 | 中〜高 |
| 完全仮想化 | VM, microVM, Kata Containers | 分離 | 高 |
| ユニカーネル | unikernel | 完全分離 | 高 |

Harang氏は、共有カーネルサンドボックスはホストカーネルの脆弱性に対して防御できないため、VM、ユニカーネル、またはKata Containersの使用を推奨している。gVisorは共有カーネルより優れた中間オプションだが、完全仮想化よりは弱いとされている。ブログでは、仮想化のオーバーヘッドはLLM API呼び出しのレイテンシに比べて通常小さいと述べている。

#### ワークスペース外への読み取り制限

機密パスに対して企業denylistを設定し、外部読み取りはサンドボックス初期化時にのみ許可することが推奨されている。

#### 承認のキャッシュ禁止

ブログの重要な指摘として、**手動承認のキャッシュや永続化を禁止する**という点がある。一度`~/.zshrc`への変更を承認した場合、その承認がキャッシュされると、後続の攻撃が追加の確認なしにコードを埋め込める可能性がある。Harang氏は、デフォルト拒否のアクションに対しては毎回新鮮な手動承認を要求するべきとしている。

#### シークレット注入

サンドボックスは空または最小限の認証情報セットで開始し、タスクに不要なシークレットを除去する。長期間有効な環境変数よりも、短命のトークンを発行するクレデンシャルブローカーの使用が推奨されている。

```python
from dataclasses import dataclass


@dataclass(frozen=True)
class SandboxSecretPolicy:
    credential_type: str
    path_or_env: str
    recommendation: str


NVIDIA_SECRET_POLICIES: list[SandboxSecretPolicy] = [
    SandboxSecretPolicy(
        credential_type="API Keys",
        path_or_env="環境変数（OPENAI_API_KEY等）",
        recommendation="タスク固有の短命トークンに置換",
    ),
    SandboxSecretPolicy(
        credential_type="AWS Credentials",
        path_or_env="~/.aws/credentials",
        recommendation="サンドボックスから除外、STS一時認証情報を注入",
    ),
    SandboxSecretPolicy(
        credential_type="SSH Keys",
        path_or_env="~/.ssh/",
        recommendation="必要な鍵のみ読み取り専用で注入",
    ),
    SandboxSecretPolicy(
        credential_type=".env Files",
        path_or_env=".env, .env.local",
        recommendation="タスク固有の最小セットのみコピー",
    ),
]
```

#### ライフサイクル管理

エフェメラルサンドボックス（例：Kata Containersを実行ごとに作成・破棄）の使用、またはVMベースのサンドボックスの場合は定期的な再作成（ブログでは週次を例示）が推奨されている。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

NVIDIAのガイダンスに基づくエージェントサンドボックス環境をAWSで構築する場合のアーキテクチャを示す。

**トラフィック量別の推奨構成**:

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト | 主要サービス |
|------|--------------|---------|-----------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $50-150 | Lambda + Bedrock + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $300-800 | Lambda + ECS Fargate + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $2,000-5,000 | EKS + Karpenter + EC2 Spot |

**Small構成の詳細**（月額$50-150）:
- **Lambda**: 1GB RAM, 60秒タイムアウト ($20/月)
- **Bedrock**: Claude 3.5 Haiku, Prompt Caching有効 ($80/月)
- **DynamoDB**: On-Demand、ポリシー・監査レコード保存 ($10/月)
- **CloudWatch**: 基本監視 ($5/月)
- **API Gateway**: REST API ($5/月)

**Medium構成の詳細**（月額$300-800）:
- **Lambda**: イベント駆動ポリシー評価 ($50/月)
- **ECS Fargate**: 0.5 vCPU, 1GB RAM × 2タスク、サンドボックスオーケストレータ ($120/月)
- **Bedrock**: Claude 3.5 Sonnet, Batch API活用 ($400/月)
- **ElastiCache Redis**: cache.t3.micro、ポリシーキャッシュ ($15/月)
- **Application Load Balancer**: ($20/月)

**Large構成の詳細**（月額$2,000-5,000）:
- **EKS**: コントロールプレーン ($72/月)
- **EC2 Spot Instances**: g5.xlarge × 2-4台 (平均$800/月、最大90%削減)
- **Karpenter**: 自動スケーリング（追加コストなし）
- **Bedrock Batch**: 50%割引活用 ($2,000/月)
- **S3**: ポリシー設定・監査ログストレージ ($20/月)
- **CloudWatch + X-Ray**: 詳細監視 ($100/月)

**コスト削減テクニック**:
- Spot Instances使用で最大90%削減（EKS + Karpenter）
- Reserved Instances購入で最大72%削減（1年コミット）
- Bedrock Batch API使用で50%削減
- Prompt Caching有効化で30-90%削減
- アイドルタイムのAuto Scaling to Zero（Fargate/Lambda）

**コスト試算の注意事項**:
- 上記は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値です
- 実際のコストはトラフィックパターン、リージョン、バースト使用量により変動します
- 最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認してください
- 開発環境とステージング環境のコストは別途考慮が必要です

### Terraformインフラコード

**Small構成 (Serverless): Lambda + Bedrock + DynamoDB**

```hcl
# --- VPC基盤 ---
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "agent-sandbox-vpc"
  cidr = "10.0.0.0/16"
  azs  = ["ap-northeast-1a", "ap-northeast-1c"]
  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]

  enable_nat_gateway   = false
  enable_dns_hostnames = true
}

# --- IAMロール（最小権限） ---
resource "aws_iam_role" "sandbox_lambda" {
  name = "agent-sandbox-lambda-role"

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
  role = aws_iam_role.sandbox_lambda.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect   = "Allow"
      Action   = ["bedrock:InvokeModel", "bedrock:InvokeModelWithResponseStream"]
      Resource = "arn:aws:bedrock:ap-northeast-1::foundation-model/anthropic.claude-3-5-haiku*"
    }]
  })
}

# --- Lambda関数（サンドボックスポリシー評価） ---
resource "aws_lambda_function" "sandbox_policy_evaluator" {
  filename      = "sandbox_policy.zip"
  function_name = "agent-sandbox-policy-evaluator"
  role          = aws_iam_role.sandbox_lambda.arn
  handler       = "index.handler"
  runtime       = "python3.12"
  timeout       = 60
  memory_size   = 1024

  environment {
    variables = {
      BEDROCK_MODEL_ID    = "anthropic.claude-3-5-haiku-20241022-v1:0"
      DYNAMODB_TABLE      = aws_dynamodb_table.sandbox_audit.name
      SANDBOX_POLICY_MODE = "strict"
    }
  }
}

# --- DynamoDB（監査ログ・ポリシー記録） ---
resource "aws_dynamodb_table" "sandbox_audit" {
  name         = "agent-sandbox-audit"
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

# --- CloudWatch アラーム ---
resource "aws_cloudwatch_metric_alarm" "sandbox_violations" {
  alarm_name          = "sandbox-policy-violations"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 1
  metric_name         = "PolicyViolations"
  namespace           = "AgentSandbox"
  period              = 300
  statistic           = "Sum"
  threshold           = 10
  alarm_description   = "サンドボックスポリシー違反が閾値超過"
}
```

**Large構成 (Container): EKS + Kata Containers**

```hcl
# --- EKSクラスタ ---
module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.0"

  cluster_name    = "agent-sandbox-cluster"
  cluster_version = "1.31"

  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets

  cluster_endpoint_public_access = true
  enable_cluster_creator_admin_permissions = true
}

# --- Karpenter（Spot優先スケーリング） ---
resource "kubectl_manifest" "karpenter_provisioner" {
  yaml_body = <<-YAML
    apiVersion: karpenter.sh/v1alpha5
    kind: Provisioner
    metadata:
      name: sandbox-spot-provisioner
    spec:
      requirements:
        - key: karpenter.sh/capacity-type
          operator: In
          values: ["spot"]
        - key: node.kubernetes.io/instance-type
          operator: In
          values: ["m6i.xlarge", "m6i.2xlarge"]
      limits:
        resources:
          cpu: "32"
          memory: "128Gi"
      providerRef:
        name: default
      ttlSecondsAfterEmpty: 30
  YAML
}

# --- Kata Containers RuntimeClass ---
resource "kubectl_manifest" "kata_runtime_class" {
  yaml_body = <<-YAML
    apiVersion: node.k8s.io/v1
    kind: RuntimeClass
    metadata:
      name: kata-containers
    handler: kata
    overhead:
      podFixed:
        memory: "160Mi"
        cpu: "250m"
  YAML
}

# --- Budget Alert ---
resource "aws_budgets_budget" "sandbox_monthly" {
  name         = "agent-sandbox-monthly-budget"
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

**本番環境での推奨設定（NVIDIAガイダンスに基づく）**:

1. **ネットワークセキュリティ**:
   - EKS: `cluster_endpoint_public_access = false`（VPN/Direct Connect経由）
   - Lambda: VPC内配置、パブリックサブネット不使用
   - エージェントからの全outbound通信をHTTPプロキシ経由に制限

2. **認証・認可**:
   - IAMロール: 最小権限の原則
   - MFA: 本番環境アクセスは必須
   - Service Account: Kubernetes RBAC + IRSA

3. **シークレット管理**:
   - AWS Secrets Manager使用、環境変数ハードコード禁止
   - シークレットローテーション（90日ごと推奨）
   - Terraform State: S3バックエンド + KMS暗号化

4. **監査・コンプライアンス**:
   - CloudTrail: 全リージョンで有効化
   - Config: リソース構成変更の追跡
   - GuardDuty: 脅威検知有効化

5. **データ保護**:
   - TLS 1.2以上必須
   - S3/DynamoDB/EBS全てKMS暗号化
   - AWS Backup自動スケジュール設定

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:

```sql
-- サンドボックスポリシー違反検知
fields @timestamp, tool_name, target_path, violation_type
| filter violation_type = "enterprise_deny"
| stats count(*) as violations by tool_name, bin(1h)
| sort violations desc

-- 承認パターン分析（キャッシュ悪用の兆候検知）
fields @timestamp, approval_type, cached
| filter cached = true
| stats count(*) as cached_approvals by bin(1h)
| filter cached_approvals > 10
```

**CloudWatch アラーム（Python）**:

```python
import boto3

cloudwatch = boto3.client("cloudwatch")

# サンドボックスポリシー違反アラート
cloudwatch.put_metric_alarm(
    AlarmName="sandbox-enterprise-deny-spike",
    ComparisonOperator="GreaterThanThreshold",
    EvaluationPeriods=1,
    MetricName="EnterpriseDenyViolations",
    Namespace="AgentSandbox",
    Period=3600,
    Statistic="Sum",
    Threshold=5,
    ActionsEnabled=True,
    AlarmActions=["arn:aws:sns:ap-northeast-1:123456789:security-alerts"],
    AlarmDescription="企業ポリシー違反（重大なセキュリティイベント）",
)

# ネットワーク出口異常検知
cloudwatch.put_metric_alarm(
    AlarmName="sandbox-network-egress-spike",
    ComparisonOperator="GreaterThanThreshold",
    EvaluationPeriods=2,
    MetricName="NetworkEgressAttempts",
    Namespace="AgentSandbox",
    Period=300,
    Statistic="Sum",
    Threshold=50,
    AlarmDescription="サンドボックスからのネットワーク出口試行が閾値超過",
)
```

**X-Ray トレーシング設定**:

```python
from aws_xray_sdk.core import patch_all, xray_recorder

patch_all()


@xray_recorder.capture("sandbox_policy_evaluation")
def evaluate_sandbox_access(tool_name: str, target_path: str) -> dict:
    """サンドボックスアクセスポリシーを評価しトレースする"""
    xray_recorder.put_annotation("tool_name", tool_name)
    xray_recorder.put_annotation("target_path", target_path)

    allowed, reason = evaluate_access(target_path, NVIDIA_RECOMMENDED_POLICIES)

    xray_recorder.put_metadata("allowed", allowed)
    xray_recorder.put_metadata("reason", reason)

    return {"allowed": allowed, "reason": reason}
```

**Cost Explorer自動レポート**:

```python
import boto3
from datetime import datetime, timedelta

ce = boto3.client("ce")

response = ce.get_cost_and_usage(
    TimePeriod={
        "Start": (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d"),
        "End": datetime.now().strftime("%Y-%m-%d"),
    },
    Granularity="DAILY",
    Metrics=["UnblendedCost"],
    GroupBy=[
        {"Type": "SERVICE", "Key": "SERVICE"},
        {"Type": "USAGE_TYPE", "Key": "USAGE_TYPE"},
    ],
)

for result in response["ResultsByTime"]:
    for group in result["Groups"]:
        service = group["Keys"][0]
        cost = float(group["Metrics"]["UnblendedCost"]["Amount"])
        if cost > 100:
            pass  # SNS通知を送信
```

### コスト最適化チェックリスト

**アーキテクチャ選択（トラフィック量で判断）**:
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
- [ ] モデル選択ロジック: 開発はHaiku ($0.25/MTok)、本番複雑タスクはSonnet ($3/MTok)
- [ ] トークン数制限: max_tokens設定で過剰生成防止

**監視・アラート（コスト異常の即時検知）**:
- [ ] AWS Budgets: 月額予算設定（80%で警告、100%でアラート）
- [ ] CloudWatch アラーム: ポリシー違反スパイク検知
- [ ] Cost Anomaly Detection: 自動異常検知（機械学習ベース）
- [ ] 日次コストレポート: SNS/Slackへ自動送信

**リソース管理**:
- [ ] 未使用リソース削除: Lambda Insights, Trusted Advisor活用
- [ ] タグ戦略: 環境別（dev/staging/prod）、プロジェクト別コスト可視化
- [ ] ライフサイクルポリシー: S3古い監査ログ自動削除（90日）
- [ ] RDS/ElastiCache: 開発環境は夜間停止（Auto Start/Stop）

## パフォーマンス最適化（Performance）

### サンドボックス方式別のオーバーヘッド

ブログでは、仮想化のオーバーヘッドはLLM API呼び出しのレイテンシに比べて通常小さいと述べている。以下はAWS上での一般的なオーバーヘッドの目安である：

| サンドボックス方式 | 起動時間 | メモリオーバーヘッド | ネットワークレイテンシ増加 |
|----------------|---------|------------------|----------------------|
| Docker（共有カーネル） | ~100ms | ~50MB | ~1ms |
| gVisor | ~200ms | ~100MB | ~2ms |
| Kata Containers | ~500ms | ~160MB | ~3ms |
| Firecracker microVM | ~125ms | ~128MB | ~2ms |

これに対してBedrock API呼び出しの典型的なレイテンシは500ms-5000msであるため、ブログの主張通り、サンドボックスのオーバーヘッドは全体のレイテンシに対して相対的に小さい。

### チューニング手法

- **コンテナイメージの最小化**: 必要最小限のパッケージのみ含め、起動時間を短縮
- **ウォームプール**: ECSやLambdaのプロビジョニング済みコンカレンシーで初回起動を高速化
- **ポリシー評価のキャッシュ**: 企業denylistやworkspace allowlistは起動時にメモリロードし、実行時評価を高速化

## 運用での学び（Production Lessons）

### NVIDIAレッドチームが発見した4つの繰り返しパターン

2026年7月の関連ブログ記事（"Four Ways to Deploy More Secure AI Agents"）では、NVIDIAレッドチームが6ヶ月間のエージェント評価で繰り返し発見した4つの問題が報告されている：

1. **アクセス制御の欠如**: エージェントがユーザーの全権限でツールを実行できる
2. **任意コード実行を許可するツール**: 入力フィルタリングだけではコード実行の安全性を保証できない
3. **ネットワーク出口制御の欠如**: 窃取したデータを外部に送信可能
4. **平文でのシークレット保存**: APIキーやクレデンシャルが環境変数やファイルに平文で存在

### 承認疲れ（Approval Fatigue）の問題

ブログで強調されている実運用上の課題として、**手動承認による承認疲れ**がある。エージェントが頻繁に承認を求めると、ユーザーは内容を確認せずに承認する習慣（habituation）が生まれる。これは空港のセキュリティ検査と同じ心理メカニズムである。

NVIDIAの対策としては、企業denylistによる自動ブロック（承認の選択肢自体を排除）と、ワークスペース内操作の自動承認（不要な承認要求の削減）を組み合わせることで、真に重要な承認のみをユーザーに提示する設計が推奨されている。

### 制約と限界

NVIDIAのガイダンスには以下の制約がある：

- **スコープの限定**: LLMの出力精度や敵対的操作された出力への対策は扱っていない（ユーザーレベルの責任とされている）
- **実装の複雑さ**: OS レベルのサンドボックス制御は、個人開発者にとって導入のハードルが高い
- **コマンドレベルallow/denylist**: ブログではOS制限で十分としてカバーしていないが、防御の深化としては有用
- **エージェント固有の対策**: 各エージェント（Claude Code、Cursor等）の実装差異に対する具体的な設定例は提供されていない

## 学術研究との関連（Academic Connection）

NVIDIAのガイダンスは、以下の学術研究と密接に関連する：

- **MiniScope（arXiv:2512.11147）**: NVIDIAの段階的アクセス制御モデルは、MiniScopeが提案する最小権限フレームワークの実践的実装と位置づけられる
- **AgentDojo（arXiv:2406.13352）**: NVIDIAが言及する「許可されたツール経由の間接的な制限ツール呼び出し」は、AgentDojoで評価されるツールフィルタリングの限界と一致する
- **Function Hijacking（arXiv:2604.20994）**: 設定ファイルへの攻撃はツール説明文への攻撃と構造的に類似しており、NVIDIAの設定ファイル書き込みブロックはこの攻撃ベクトルへの対策となる

## まとめと実践への示唆

NVIDIAのAIレッドチームが提示したガイダンスの要点は以下の通りである：

1. **OS レベルの強制が不可欠**: アプリケーション層のツール呼び出し検査だけでは不十分であり、OS レベルのサンドボックス制御が必要である
2. **必須制御は3つ**: ネットワーク出口制御、ワークスペース外書き込みブロック、エージェント設定ファイル書き込みブロック
3. **承認のキャッシュは禁止**: セキュリティ上重要なアクションの承認を永続化してはならない
4. **カーネル仮想化を推奨**: 共有カーネルサンドボックスよりもVM/microVM/Kata Containersが望ましい
5. **シークレットの最小注入**: サンドボックスにはタスクに必要な最小限の認証情報のみを注入する

Zenn記事の4層防御（スキーマ検証→引数バリデーション→権限制御→ハニーポット検出）に対して、NVIDIAのガイダンスは**その外側のインフラ層での強制**を提供する。アプリケーション層の防御とOS/インフラ層の防御を組み合わせることで、単一障害点のない多層防御を実現できる。

## 参考文献

- **Blog URL**: [Practical Security Guidance for Sandboxing Agentic Workflows and Managing Execution Risk](https://developer.nvidia.com/blog/practical-security-guidance-for-sandboxing-agentic-workflows-and-managing-execution-risk/)
- **Related NVIDIA posts**: [How Code Execution Drives Key Risks in Agentic AI Systems](https://developer.nvidia.com/blog/how-code-execution-drives-key-risks-in-agentic-ai-systems/), [From Assistant to Adversary: Exploiting Agentic AI Developer Tools](https://developer.nvidia.com/blog/?p=112277)
- **Related Papers**: [MiniScope (arXiv:2512.11147)](https://arxiv.org/abs/2512.11147), [Function Hijacking (arXiv:2604.20994)](https://arxiv.org/abs/2604.20994)
- **Related Zenn article**: [Function Callingセキュリティ実装入門](https://zenn.dev/0h_n0/articles/e04c61eccf6d93)
