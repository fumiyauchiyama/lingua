#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
2つのPyTorchモデルのパラメータ差分を層ごと・パーツ（線形層、Attention層など）ごとに確認するスクリプト

使い方:
    python compare_models.py --model1 path/to/model1.pth --model2 path/to/model2.pth
"""

import torch
import argparse
import json

def calculate_parameter_diff(model1, model2):
    """
    model1とmodel2のstate_dictからパラメータ差分（L2ノルム）を計算する。
    """
    sd1 = model1["model"]
    sd2 = model2["model"]
    
    diff_dict = {}
    for key in sd1:
        if key in sd2:
            # 各パラメータの差分のL2ノルムを計算
            diff = sd1[key] - sd2[key]
            diff_norm = torch.norm(diff).item()
            diff_dict[key] = diff_norm
        else:
            print(f"キー {key} は model2 に存在しません。")
    return diff_dict

def filter_differences_by_layer(diff_dict):
    """
    キー名に応じて、線形層とAttention層のパラメータ差分を抽出する。
    ※キー名は実装により異なるため、必要に応じて調整してください。
    """
    # 'tok_embeddings'を含むキーを抽出（トークン埋め込み層）
    embedding_diffs = {k: v for k, v in diff_dict.items() if 'tok_embeddings' in k}
    # 'linear'を含むキーを抽出（線形層）
    linear_diffs = {k: v for k, v in diff_dict.items() if 'feed_forward' in k}
    # 'attn'または'attention'を含むキーを抽出（Attention層）
    attention_diffs = {k: v for k, v in diff_dict.items() if 'attention' in k}
    return embedding_diffs, linear_diffs, attention_diffs

def main(args):
    # モデルファイルを読み込み（必要に応じてmap_locationを設定）
    model1 = torch.load(args.model1, map_location='cpu', weights_only=True)
    model2 = torch.load(args.model2, map_location='cpu', weights_only=True)

    # パラメータ差分の計算
    diff_dict = calculate_parameter_diff(model1, model2)
    embedding_diffs, linear_diffs, attention_diffs = filter_differences_by_layer(diff_dict)

    print("全パラメータの差分:")
    for key, value in diff_dict.items():
        print(f"{key}: {value}")

    print("\nトークン埋め込み層の差分:")
    for key, value in embedding_diffs.items():
        print(f"{key}: {value}")

    print("\n線形層の差分:")
    for key, value in linear_diffs.items():
        print(f"{key}: {value}")

    print("\nAttention層の差分:")
    for key, value in attention_diffs.items():
        print(f"{key}: {value}")

    # diff_dictの保存
    with open(f'diff_dict_{args.model1[44:60]}_{args.model2[44:60]}.json', 'w') as f:
        json.dump(diff_dict, f)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description="同一アーキテクチャを持つ2つのPyTorchモデル間のパラメータ差分を計算するスクリプト"
    )
    parser.add_argument('--model1', type=str, required=True, help="1つ目のモデルのファイルパス（例: model1.pth）")
    parser.add_argument('--model2', type=str, required=True, help="2つ目のモデルのファイルパス（例: model2.pth）")
    args = parser.parse_args()
    main(args)
