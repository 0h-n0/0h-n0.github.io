---
layout: post
title: "OSDI 2024論文解説: Sabre — ハードウェア支援スナップショット圧縮によるサーバーレスMicroVMの高速化"
description: "Intel IAAを活用しmicroVMスナップショットを4.5倍圧縮、コールドスタートを20%削減するSabreの仕組みを解説"
categories: [blog, paper, conference]
tags: [serverless, microVM, Firecracker, snapshot, cold-start, hardware-acceleration, OSDI]
date: 2026-12-13 09:10:00 +0900
source_type: conference
conference: OSDI 2024
source_url: https://www.usenix.org/conference/osdi24/presentation/lazarev
zenn_article: cea63d16b0cef0
zenn_url: https://zenn.dev/0h_n0/articles/cea63d16b0cef0
math: true
mermaid: true
target_audience: "修士学生レベル"
---

## 論文概要（Abstract）

本記事は [Sabre: Hardware-Accelerated Snapshot Compression for Serverless MicroVMs（OSDI 2024）](https://www.usenix.org/conference/osdi24/presentation/lazarev) の解説記事です。

Sabreは、Intel IAA（In-Memory Analytics Accelerator）を活用してサーバーレスmicroVMのスナップショットをハードウェア支援で圧縮・復元するシステムである。Lazarevらは、IAAによるDEFLATE圧縮がmicroVMスナップショットを最大4.5倍に圧縮し、解凍オーバーヘッドをほぼゼロに抑えながらメモリ復元を最大55%高速化できると報告している。この結果、既に最適化済みのスナップショットベースラインに対してエンドツーエンドのコールドスタート時間をさらに20%削減できるとされる。

この記事は [Zenn記事: AgentCore Runtime V2のセッション設計とコールドスタート段階的削減の実装パターン](https://zenn.dev/0h_n0/articles/cea63d16b0cef0) の深掘りです。

## 情報源

- **会議名**: OSDI 2024（18th USENIX Symposium on Operating Systems Design and Implementation）
- **開催日**: 2024年7月10〜12日、Santa Clara, CA, USA
- **URL**: [https://www.usenix.org/conference/osdi24/presentation/lazarev](https://www.usenix.org/conference/osdi24/presentation/lazarev)
- **著者**: Nikita Lazarev, Varun Gohil（MIT CSAIL）、James Tsai, Andy Anderson, Bhushan Chitlur（Intel Labs）、Zhiru Zhang（Cornell University）、Christina Delimitrou（MIT CSAIL）
- **アーティファクト評価**: Available, Functional, Reproduced（3つのバッジ取得）
- **コード**: [オープンソースとして公開](https://www.usenix.org/conference/osdi24/presentation/lazarev)

## カンファレンス情報

**OSDIについて**: OSDI（USENIX Symposium on Operating Systems Design and Implementation）は、オペレーティングシステムおよびシステムソフトウェア分野における最高峰の国際会議の1つである。SOSPと並び、システム分野のトップカンファレンスとして広く認知されている。本論文はOSDI 2024に採択され、USENIX Open Accessとしてフルテキストが公開されている。アーティファクト評価では3つのバッジ（Available, Functional, Reproduced）を取得しており、実験の再現性が第三者により検証されている。

## 背景と動機（Background & Motivation）

サーバーレスコンピューティングでは、AWS Firecrackerに代表される軽量VMM（microVM）がファンクション実行のサンドボックスとして広く利用されている。しかし、ファンクション起動時のコールドスタートが大きな課題となっている。コールドスタートにはVM起動だけでなく、ソフトウェア依存関係の初期化やモデルロードなどが含まれ、全体で数秒に達することがある。

この課題に対する有力なアプローチがVMスナップショッティングである。初期化済みVMのメモリ状態をファイルに保存し、次回起動時にスクラッチからのブートではなくスナップショットから復元する。しかし、スナップショットのサイズが大きいとディスクI/Oがボトルネックとなる。メモリのロスレス圧縮によりスナップショットサイズを削減できるが、ソフトウェアベースの圧縮・解凍はCPUコストが高く、VM復元のクリティカルパス上で使うには不適切であった。

Lazarevらは、Intel 4th Gen Xeon Scalable Processor（Sapphire Rapids）に搭載されたIAAハードウェアアクセラレータを活用することで、この圧縮/解凍のボトルネックを解消するアプローチを提案している。

## 主要な貢献（Key Contributions）

論文で著者らが主張する主要な貢献は以下の3点である：

- **貢献1**: IAAアクセラレータの圧縮/解凍性能に関する初の公開ベンチマーク。メモリページ圧縮で2〜4.5倍の圧縮率、ソフトウェア対比で最大13.5倍の圧縮速度向上、解凍では約10倍の高速化を報告
- **貢献2**: IAAベースの汎用メモリプリフェッチシステム「Sabre」の設計・実装。Single-chunk方式とScattered方式の2つの復元設計を提供し、スナップショットのスパーシティに応じて最適な方式を選択
- **貢献3**: Firecracker VMM v1.5.0との統合評価。C++17で約3,500行のコードとして実装し、Rust FFI経由でFirecrackerに50行で統合。広範なサーバーレスベンチマークでエンドツーエンドの評価を実施

## 技術的詳細（Technical Details）

### Intel IAA（In-Memory Analytics Accelerator）の仕組み

IAAはIntel 4th Gen Xeon（Sapphire Rapids）のアンコア部分にPCIeデバイスとして統合されたハードウェアアクセラレータである。メモリコントローラとLLC（Last Level Cache）の近傍に配置され、DEFLATE（RFC 1951）ベースのロスレス圧縮/解凍をサポートする。

論文で説明されているIAAの主要な特徴は以下の通りである：

- **SVM（Shared Virtual Memory）**: アプリケーションの仮想アドレス空間を直接共有し、ユーザー空間から透過的にアクセス可能
- **非同期・非ブロッキング処理**: 複数のDescriptorを同時にサブミットし、並列処理が可能
- **PRS（Page Request Service）**: ディスクからのデータフェッチとIAA処理をオーバーラップさせ、解凍レイテンシを隠蔽

IAAの圧縮は3つのモードで動作する：

| モード | 動作内容 | 用途 |
|--------|---------|------|
| Huffman-mode | 4KBウィンドウでLZ77辞書符号化 + 事前定義Huffmanテーブルによるエンコード | 高速圧縮 |
| Statistics-mode | 入力データの統計分布をサンプリングし、最適Huffmanテーブルを構築 | 高圧縮率の前処理 |
| Huffman-Generation mode | Statistics-modeの結果からHuffmanテーブルを生成 | テーブル最適化 |

これらを組み合わせた4つの圧縮スタイルが定義されている（論文Table 1より）：

| スタイル | 説明 | 圧縮率 | 速度 |
|---------|------|--------|------|
| Fixed Block | 標準的な静的DEFLATE | 低 | 高速 |
| Static Block | ユーザー定義Huffmanテーブル使用 | 中〜高 | 高速 |
| Dynamic Block | 2パス（Statistics + Huffman） | 高 | 中速 |
| Canned | 複数ブロック間でHuffmanテーブルを共有 | 中〜高 | 高速（散在データ向け） |

### Sabreの2つの復元設計

Sabreはスナップショット復元に2つのアプローチを提供している：

```mermaid
graph TD
    A[スナップショットファイル] --> B{スパーシティ判定}
    B -->|連続ページが多い<br>sparsity > 4| C[Scattered Prefetching]
    B -->|散在ページ<br>sparsity ≤ 4| D[Single-chunk Prefetching]
    C --> E[IAA: scattered decompress]
    E --> F[ゲストメモリに直接DMA]
    D --> G[IAA: 連続decompress]
    G --> H[メモリプール経由]
    H --> I[userfaultfdでゲストメモリに配置]
```

**Single-chunk Prefetching**（図7-B）: 圧縮されたスナップショットを連続メモリ領域として解凍し、`userfaultfd`を使ってゲスト物理メモリの正しいアドレスに配置する。IAA処理が連続DMAで効率的になり、PRS経由のディスクI/Oもシーケンシャルになる利点がある一方、ページコピーのコストが発生する。

**Scattered Prefetching**（図7-C）: 解凍された各パーティションをゲスト物理メモリの対応アドレスに直接DMAする。ページコピーを回避できるが、散在したDMAの管理オーバーヘッドとPRS効率の低下が生じる。

論文の実験（論文Figure 8）によると、スパーシティ（連続ページ数）が4を超える場合はScattered方式が、4以下の場合はSingle-chunk方式が高速であると報告されている。

### スナップショット作成パイプライン

スナップショット作成はVM復元のクリティカルパスの外にあるため、最高の圧縮率を重視する。Sabreのスナップショット作成は以下の手順で行われる：

1. IAAをStatistics modeで実行し、全ダーティページの統計分布を収集
2. 収集した分布からHuffmanテーブルを構築
3. Cannedスタイルでダーティページを圧縮（散在する4KBページに適した方式）
4. 圧縮ストリームとHuffmanテーブルをスナップショットファイルに書き出し
5. パーティションファイル（各ページのオフセット・元サイズ・圧縮サイズ）を生成

### アルゴリズム（擬似コード）

Sabreのメモリ復元プロセスを擬似コードで示す（論文の設計に基づく）：

```python
from dataclasses import dataclass
from enum import Enum


class PrefetchMode(Enum):
    SINGLE_CHUNK = "single_chunk"
    SCATTERED = "scattered"


@dataclass
class Partition:
    guest_phys_addr: int
    compressed_offset: int
    compressed_size: int
    original_size: int


def select_prefetch_mode(partitions: list[Partition]) -> PrefetchMode:
    """スパーシティに基づいて復元方式を選択

    論文Figure 8に基づき、連続ページ数 > 4ならScattered方式を使用
    """
    avg_contiguous = compute_avg_contiguous_pages(partitions)
    if avg_contiguous > 4:
        return PrefetchMode.SCATTERED
    return PrefetchMode.SINGLE_CHUNK


def restore_snapshot_with_sabre(
    snapshot_path: str,
    partition_file: str,
    guest_memory_fd: int,
    iaa_device: "IAADevice",
) -> None:
    """Sabreによるスナップショット復元メインループ

    1. スナップショットファイルをshared mmapでマップ（PRS経由のI/O）
    2. パーティションファイルからメタデータを読み込み
    3. スパーシティに応じた方式で解凍・ページインストール
    """
    partitions = load_partition_file(partition_file)
    huffman_tables = load_huffman_tables(snapshot_path)
    mode = select_prefetch_mode(partitions)

    # shared mmapでスナップショットをマップ（pre-faultなし）
    # PRS経由でIAAがディスクI/Oを自動的に処理
    snapshot_mmap = mmap_shared(snapshot_path, prefault=False)

    if mode == PrefetchMode.SINGLE_CHUNK:
        # 連続領域に解凍 → userfaultfdでゲストメモリに配置
        decompressed_buf = allocate_from_pool(sum(p.original_size for p in partitions))
        iaa_device.decompress_canned(
            src=snapshot_mmap,
            dst=decompressed_buf,
            huffman_tables=huffman_tables,
        )
        install_pages_via_userfaultfd(guest_memory_fd, partitions, decompressed_buf)
    else:
        # 各パーティションをゲストメモリの対応アドレスに直接DMA
        for partition in partitions:
            iaa_device.decompress_scattered(
                src=snapshot_mmap[partition.compressed_offset:],
                dst_guest_addr=partition.guest_phys_addr,
                size=partition.compressed_size,
                huffman_tables=huffman_tables,
            )
```

## 実装のポイント（Implementation）

Sabreの実装における要点を論文から整理する：

**言語とコード規模**: C++17で約3,500行。Firecracker VMM（Rust）とはFFI経由で統合し、VMM側の変更はわずか50行。Intel QPL（Query Processing Library）v1.3.1をバックエンドとして使用している。

**PRS（Page Request Service）の活用**: IAA解凍の入力としてスナップショットファイルをshared mmapで（pre-faultなしで）マップすることで、IAAのPRSメカニズムがディスクI/Oを自動的に処理する。論文Figure 6の計測では、PRS経由のスループットがシーケンシャルディスクリード帯域幅の10〜15%減に収まっており、解凍時間がディスクI/Oに完全にオーバーラップすると報告されている。

**メモリプール**: Single-chunk方式での解凍バッファにメモリプールを使用し、復元プロセス間で再利用する。プールを無効化した場合、論文によると約10%のメモリ復元時間増加が生じるとされる。

**制約と限界**:
- 現時点ではIAAはIntel 4th Gen Xeon（Sapphire Rapids）以降でのみ利用可能であり、ARM/AMDプロセッサでは動作しない
- IAAのDescriptorチェイニング/バッチングが未サポートのため、Scattered方式では各Descriptorを個別にサブミットする必要がある
- Block-on-fault + O_DIRECTの組み合わせによるさらなる最適化は「future work」として残されている
- 圧縮率はワークロードのメモリパターンに依存し、ランダムデータでは圧縮効果が低い

## 実験結果（Results）

### IAAのマイクロベンチマーク

論文Section 3の特性評価で報告されている主要な結果：

| 指標 | 結果（論文Figure 1, 2より） |
|------|---------------------------|
| 圧縮速度（vs ソフトウェア） | Fixed: 最大13.5倍高速、Dynamic: 最大6.1倍高速 |
| 解凍速度（vs ソフトウェア） | 約10倍高速 |
| microVMスナップショットの圧縮速度向上 | 最大9倍 |
| 散在4KBページのCanned圧縮/解凍 | 連続領域のDynamic圧縮とほぼ同等の効率 |
| 並列エンジン（32PE）使用時のレイテンシ削減 | 圧縮: 4〜7倍、解凍: 最大17倍（論文Figure 4より） |

### エンドツーエンドのサーバーレスベンチマーク

論文Section 5のエンドツーエンド評価で報告されている結果（論文Figure 11, 12およびTable 3より）：

**Diffスナップショット（Firecrackerデフォルト）での結果**:
- 圧縮率: 最大4倍、平均2.5倍
- コールドスタートへの負の影響なし、一部アプリケーションで最大60%のコールドスタート削減

**REAP Working Setでの結果**:

| ベンチマーク | 圧縮率 | プリフェッチ高速化 | コールドスタート削減 |
|-------------|--------|-------------------|-------------------|
| python-list（合成） | 高 | 70% | 大 |
| dna-visualization | 高 | 有意 | 有意 |
| 全ベンチマーク平均 | 3.2倍 | 25〜55% | 最大20% |

著者らは、Working Setファイルの方がDiffスナップショットよりも圧縮しやすく、平均3.2倍（最大4.7倍）の圧縮率を達成したと報告している。プリフェッチ時間の高速化は25〜55%で、エンドツーエンドのコールドスタート改善は最大20%であった。

**重要な注意点**: これらの数値は著者ら自身のテストベッド（Intel Xeon Gold 6438Y+、SSD 550MB/sシーケンシャルリード帯域）での計測値であり、異なるハードウェア構成では結果が異なる可能性がある。

## 実運用への応用（Practical Applications）

### Amazon Bedrock AgentCore Runtime V2との関連

Zenn記事で解説したAgentCore Runtime V2は、microVMスナップショットを活用してコンテナイメージサイズ非依存の高速起動（P75で1.9〜2.0秒）を実現している。Sabreで提案されているハードウェア支援圧縮は、このV2アーキテクチャの性能をさらに引き上げる可能性がある。

**具体的な適用ポイント**:

- **スナップショットストレージ削減**: V2ではスナップショットにメモリ上のプロセス状態・ファイルシステム・実行中プロセスが含まれる。Sabreの圧縮（平均2.5〜3.2倍）により、マルチテナント環境でのストレージコスト削減が期待できる
- **memoryフック/diskフックとの統合**: V2のウォームアップフックでロードされたデータがスナップショットに含まれる。SabreのCanned圧縮スタイルは、散在する4KBメモリページの効率的な圧縮に適しており、フックで初期化されたデータの圧縮保存に応用できる
- **コールドスタートの最後の壁**: V2のスナップショット起動でP75が約2秒に改善されているが、スナップショットの転送・復元時間の削減でさらなる高速化の余地がある。ただし、現時点でAgentCoreが内部的にIAAを使用しているかは公表されていない

**制約**: IAAはIntel 4th Gen Xeon以降のプロセッサでのみ利用可能であり、AWSのすべてのインスタンスタイプで使えるわけではない。AgentCoreのmicroVM基盤がIAA対応ハードウェア上で稼働しているかはAWS非公開の実装詳細である。

## Production Deployment Guide

### AWS実装パターン（コスト最適化重視）

Sabreの知見をAWS環境で活用する場合、スナップショットベースのサーバーレス基盤を構築する際のコスト最適化が重要となる。以下はFirecracker/microVMベースのワークロードを想定した構成例である。

**注意**: 以下のコスト試算は2026年12月時点のAWS ap-northeast-1（東京）リージョン料金に基づく概算値であり、実際のコストはトラフィックパターン、リージョン、バースト使用量により変動する。最新料金は [AWS料金計算ツール](https://calculator.aws/) で確認すること。

| 規模 | 月間リクエスト | 推奨構成 | 月額コスト | 主要サービス |
|------|--------------|---------|-----------|------------|
| **Small** | ~3,000 (100/日) | Serverless | $50-150 | Lambda + S3 + DynamoDB |
| **Medium** | ~30,000 (1,000/日) | Hybrid | $300-800 | Lambda + ECS Fargate + ElastiCache |
| **Large** | 300,000+ (10,000/日) | Container | $2,000-5,000 | EKS + EC2 (Sapphire Rapids) + S3 |

**Small構成の詳細** (月額$50-150):
- **Lambda**: 1GB RAM, 30秒タイムアウト ($20/月) — SnapStartでスナップショット復元
- **S3**: スナップショットストレージ ($5/月) — Sabre圧縮で2.5〜3.2倍削減
- **DynamoDB**: メタデータ管理 On-Demand ($10/月)
- **CloudWatch**: 基本監視 ($5/月)

**Large構成の詳細** (月額$2,000-5,000):
- **EKS**: コントロールプレーン ($72/月)
- **EC2**: m7i.xlarge (Sapphire Rapids, IAA対応) × 2-4台 ($600-1,200/月)
- **S3**: 圧縮スナップショット保存 ($50/月)
- **CloudWatch + X-Ray**: 詳細監視 ($100/月)

**コスト削減テクニック**:
- Sabre圧縮（平均3.2倍）によるスナップショットストレージコスト削減
- Spot Instances活用（m7i系）で最大90%削減
- S3 Intelligent-Tieringでスナップショットのアクセス頻度に応じた自動階層化
- Lambda SnapStartによるJavaベースのサーバーレス関数のコールドスタート削減

### Terraformインフラコード

**Small構成 (Serverless): Lambda SnapStart + S3スナップショット**

```hcl
# --- S3バケット（スナップショット保存） ---
resource "aws_s3_bucket" "snapshots" {
  bucket = "microvm-snapshots-compressed"
}

resource "aws_s3_bucket_lifecycle_configuration" "snapshots_lifecycle" {
  bucket = aws_s3_bucket.snapshots.id

  rule {
    id     = "archive-old-snapshots"
    status = "Enabled"

    transition {
      days          = 30
      storage_class = "INTELLIGENT_TIERING"
    }

    expiration {
      days = 90
    }
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "snapshots_enc" {
  bucket = aws_s3_bucket.snapshots.id

  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "aws:kms"
    }
  }
}

# --- IAMロール（最小権限） ---
resource "aws_iam_role" "lambda_snapshot" {
  name = "lambda-snapshot-role"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Action = "sts:AssumeRole"
      Effect = "Allow"
      Principal = { Service = "lambda.amazonaws.com" }
    }]
  })
}

resource "aws_iam_role_policy" "snapshot_access" {
  role = aws_iam_role.lambda_snapshot.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Effect   = "Allow"
        Action   = ["s3:GetObject", "s3:PutObject"]
        Resource = "${aws_s3_bucket.snapshots.arn}/*"
      },
      {
        Effect   = "Allow"
        Action   = ["dynamodb:GetItem", "dynamodb:PutItem", "dynamodb:Query"]
        Resource = aws_dynamodb_table.snapshot_metadata.arn
      }
    ]
  })
}

# --- Lambda関数（SnapStart有効化） ---
resource "aws_lambda_function" "snapshot_handler" {
  filename      = "lambda.zip"
  function_name = "snapshot-restore-handler"
  role          = aws_iam_role.lambda_snapshot.arn
  handler       = "index.handler"
  runtime       = "java21"
  timeout       = 30
  memory_size   = 1024

  snap_start {
    apply_on = "PublishedVersions"
  }

  environment {
    variables = {
      SNAPSHOT_BUCKET = aws_s3_bucket.snapshots.id
      METADATA_TABLE  = aws_dynamodb_table.snapshot_metadata.name
    }
  }
}

# --- DynamoDB（スナップショットメタデータ） ---
resource "aws_dynamodb_table" "snapshot_metadata" {
  name         = "snapshot-metadata"
  billing_mode = "PAY_PER_REQUEST"
  hash_key     = "snapshot_id"
  range_key    = "created_at"

  attribute {
    name = "snapshot_id"
    type = "S"
  }

  attribute {
    name = "created_at"
    type = "S"
  }

  ttl {
    attribute_name = "expire_at"
    enabled        = true
  }
}

# --- CloudWatchアラーム ---
resource "aws_cloudwatch_metric_alarm" "snapshot_restore_duration" {
  alarm_name          = "snapshot-restore-slow"
  comparison_operator = "GreaterThanThreshold"
  evaluation_periods  = 2
  metric_name         = "Duration"
  namespace           = "AWS/Lambda"
  period              = 300
  statistic           = "p99"
  threshold           = 5000
  alarm_description   = "スナップショット復元レイテンシP99が5秒を超過"

  dimensions = {
    FunctionName = aws_lambda_function.snapshot_handler.function_name
  }
}
```

**Large構成 (Container): EKS + Sapphire Rapids (IAA対応)**

```hcl
# --- VPC基盤 ---
module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.0"

  name = "microvm-snapshot-vpc"
  cidr = "10.0.0.0/16"
  azs  = ["ap-northeast-1a", "ap-northeast-1c"]

  private_subnets = ["10.0.1.0/24", "10.0.2.0/24"]
  public_subnets  = ["10.0.101.0/24", "10.0.102.0/24"]

  enable_nat_gateway   = true
  single_nat_gateway   = true
  enable_dns_hostnames = true
}

# --- EKSクラスタ ---
module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.0"

  cluster_name    = "microvm-snapshot-cluster"
  cluster_version = "1.31"

  vpc_id     = module.vpc.vpc_id
  subnet_ids = module.vpc.private_subnets

  cluster_endpoint_public_access = true

  enable_cluster_creator_admin_permissions = true
}

# --- Karpenter (IAA対応インスタンス優先) ---
resource "kubectl_manifest" "karpenter_nodepool" {
  yaml_body = <<-YAML
    apiVersion: karpenter.sh/v1
    kind: NodePool
    metadata:
      name: sapphire-rapids-pool
    spec:
      template:
        spec:
          requirements:
            - key: karpenter.sh/capacity-type
              operator: In
              values: ["spot", "on-demand"]
            - key: node.kubernetes.io/instance-type
              operator: In
              values: ["m7i.xlarge", "m7i.2xlarge", "c7i.xlarge"]
          nodeClassRef:
            group: karpenter.k8s.aws
            kind: EC2NodeClass
            name: default
      limits:
        cpu: "32"
        memory: "128Gi"
      disruption:
        consolidationPolicy: WhenEmptyOrUnderutilized
        consolidateAfter: 60s
  YAML
}

# --- AWS Budgets ---
resource "aws_budgets_budget" "monthly" {
  name         = "microvm-monthly-budget"
  budget_type  = "COST"
  limit_amount = "5000"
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

### 運用・監視設定

**CloudWatch Logs Insights クエリ**:

```sql
-- スナップショット復元レイテンシ分析
fields @timestamp, snapshot_id, restore_duration_ms, compression_ratio
| stats pct(restore_duration_ms, 50) as p50,
        pct(restore_duration_ms, 95) as p95,
        pct(restore_duration_ms, 99) as p99,
        avg(compression_ratio) as avg_ratio
  by bin(1h)

-- 圧縮効率の異常検知
fields @timestamp, snapshot_id, original_size_mb, compressed_size_mb
| stats avg(original_size_mb / compressed_size_mb) as avg_ratio by bin(1h)
| filter avg_ratio < 1.5
```

**CloudWatch アラーム設定（Python）**:

```python
import boto3

cloudwatch = boto3.client("cloudwatch")

cloudwatch.put_metric_alarm(
    AlarmName="snapshot-restore-p99-spike",
    ComparisonOperator="GreaterThanThreshold",
    EvaluationPeriods=2,
    MetricName="RestoreDuration",
    Namespace="Custom/MicroVM",
    Period=300,
    Statistic="p99",
    Threshold=3000,
    ActionsEnabled=True,
    AlarmActions=["arn:aws:sns:ap-northeast-1:123456789:ops-alerts"],
    AlarmDescription="スナップショット復元P99が3秒超過（圧縮効率低下の可能性）",
)
```

**X-Ray トレーシング設定**:

```python
from aws_xray_sdk.core import xray_recorder, patch_all

patch_all()


@xray_recorder.capture("snapshot_restore")
def restore_from_snapshot(snapshot_id: str) -> dict:
    xray_recorder.put_annotation("snapshot_id", snapshot_id)

    compressed = fetch_snapshot(snapshot_id)
    xray_recorder.put_metadata("compressed_size_bytes", len(compressed))

    decompressed = decompress(compressed)
    xray_recorder.put_metadata("decompressed_size_bytes", len(decompressed))
    xray_recorder.put_metadata(
        "compression_ratio", len(decompressed) / len(compressed)
    )

    return {"status": "restored", "snapshot_id": snapshot_id}
```

### コスト最適化チェックリスト

**アーキテクチャ選択**:
- [ ] ~100 req/日 → Lambda SnapStart + S3 - $50-150/月
- [ ] ~1,000 req/日 → ECS Fargate + S3 - $300-800/月
- [ ] 10,000+ req/日 → EKS + Sapphire Rapids EC2 - $2,000-5,000/月

**スナップショット最適化**:
- [ ] スナップショット圧縮の有効化（S3保存前にDEFLATE圧縮）
- [ ] Working Set推定の導入（Diffスナップショットより高圧縮率）
- [ ] スナップショットの差分更新（フルスナップショット再作成の回避）
- [ ] S3 Intelligent-Tieringでアクセス頻度に応じたストレージ階層化
- [ ] TTL設定で古いスナップショットの自動削除

**リソース最適化**:
- [ ] EC2: m7i系（Sapphire Rapids）のSpot Instances活用で最大90%削減
- [ ] Lambda: SnapStart有効化でJavaのコールドスタート削減
- [ ] ECS/EKS: アイドルタイムのスケールダウン

**LLMコスト削減（AgentCoreとの組み合わせ時）**:
- [ ] Bedrock Batch API使用で50%割引
- [ ] Prompt Caching有効化で30-90%削減
- [ ] モデル選択: 簡易タスクにHaiku、複雑タスクにSonnet

**監視・アラート**:
- [ ] AWS Budgets: 月額予算設定（80%で警告）
- [ ] CloudWatch: スナップショット復元レイテンシP99の監視
- [ ] Cost Anomaly Detection: 自動異常検知
- [ ] 日次コストレポート: SNS/Slackへ自動送信

**リソース管理**:
- [ ] 未使用スナップショットの定期クリーンアップ
- [ ] タグ戦略: 環境別・プロジェクト別のコスト可視化
- [ ] S3ライフサイクルポリシー: 90日経過でスナップショット削除

## 関連研究（Related Work）

- **REAP (ASPLOS 2021)**: Working Set推定に基づくスナップショットプリフェッチの先駆的研究。Sabreの評価ベースラインとして使用されており、SabreはREAPに対してさらに20%のコールドスタート削減を達成したと報告されている
- **FaaSnap (EuroSys 2022)**: microVMスナップショットの効率的なプリフェッチを提案。Sabreと同様にFirecrackerベースだが、ハードウェア支援は使用しない
- **SnapShare (arXiv 2610.13318, 2026)**: Sabreをベースラインとして引用し、「state-of-the-art serverless cold start optimization system」と位置づけている。複数テナント間でスナップショットの重複排除を行う研究
- **Spice (arXiv 2509.14292, 2025)**: OSカーネル共同設計によるコールドスタート削減。Sabreとは異なり、ハードウェアアクセラレータではなくOS側の最適化に焦点を当てている

## まとめと今後の展望

Sabreは、Intel IAAというハードウェアアクセラレータを活用することで、ソフトウェアベースでは実用的でなかったmicroVMスナップショットの圧縮/解凍をクリティカルパス上で可能にした研究である。著者らは、スナップショットを最大4.5倍に圧縮し、解凍オーバーヘッドをほぼゼロに抑えながらメモリ復元を最大55%高速化できると報告している。エンドツーエンドでは最大20%のコールドスタート削減が確認されている。

ただし、IAAはIntel Sapphire Rapids以降のプロセッサでのみ利用可能であり、汎用性には制約がある。また、現時点でAWS AgentCore Runtime V2がIAAを内部的に使用しているかは公表されていない。今後、DescriptorチェイニングのサポートやBlock-on-fault + O_DIRECTの統合、CXL/RDMAを活用した階層的メモリプーリング（Aquifer等）との連携が研究の方向性として期待される。

## 参考文献

- **Conference URL**: [https://www.usenix.org/conference/osdi24/presentation/lazarev](https://www.usenix.org/conference/osdi24/presentation/lazarev)
- **Paper PDF**: [https://usenix.org/system/files/osdi24-lazarev_1.pdf](https://usenix.org/system/files/osdi24-lazarev_1.pdf)
- **Related Zenn article**: [https://zenn.dev/0h_n0/articles/cea63d16b0cef0](https://zenn.dev/0h_n0/articles/cea63d16b0cef0)
- **REAP (ASPLOS 2021)**: [https://infoscience.epfl.ch/record/283308](https://infoscience.epfl.ch/record/283308)
- **Firecracker**: [https://github.com/firecracker-microvm/firecracker](https://github.com/firecracker-microvm/firecracker)

---

:::message
この記事はAI（Claude Code）により自動生成されました。内容の正確性については論文原文で検証していますが、実際の利用時は論文およびAWS公式ドキュメントもご確認ください。
:::
