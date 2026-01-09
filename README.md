# 🪞 3D Mirror Detector - Détection & Segmentation Miroirs 3D

**Détecteur neuronal miroirs en scènes 3D (RGB+Depth).** Masques précis + raffinement profondeur miroirs. CVPR/Mirror3D inspired.

[![Streamlit](https://img.shields.io/badge/Streamlit-Demo-FF1493?logo=streamlit)](https://3d-mirror-detector.streamlit.app)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1-EE4C2C?logo=pytorch)](https://pytorch.org)
[![Python](https://img.shields.io/badge/Python-3.10-3776AB?logo=python)](https://python.org)
[![License](https://img.shields.io/github/license/salimklibi/3d_mirror_detector)](LICENSE)

## 🎯 Problématique
**Miroirs cassent reconstruction 3D** (ScanNet, Matterport3D): profondeur infinie/erreurs. Notre CNN détecte + segmente + raffine depth.

**Input:** RGB + Depth brut  
**Output:** Masque miroir + Depth corrigé

![demo](demo.gif)

## 🚀 Quick Demo
```bash
git clone https://github.com/salimklibi/3d_mirror_detector1
cd 3d_mirror_detector1
pip install -r requirements.txt
streamlit run app.py  # Upload image/depth → Détection live!
