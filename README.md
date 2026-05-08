# 聚变等离子体中电磁波束追踪模拟程序

这是毕业设计展示版程序，包含托卡马克圆截面近似背景场、平衡剖面计算、O/X 模传播判据、天线波束追踪和 Streamlit 可视化界面。

## 本地运行

```bash
pip install -r requirements.txt
python -m streamlit run tokamak_app_final.py
```

也可以运行入口文件：

```bash
python -m streamlit run app.py
```

## 文件说明

- `tokamak_0428_final.py`：核心计算程序，包括参数建模、平衡剖面、折射率平方、射线追踪和离线图片导出函数。
- `tokamak_app_final.py`：Streamlit 交互界面。
- `app.py`：在线部署入口文件。
- `requirements.txt`：Python 依赖。
- `.streamlit/config.toml`：Streamlit 主题配置。
- `packages.txt`：在线 Linux 环境安装中文字体，避免图标题中文乱码。

## 在线部署到 Streamlit Community Cloud

1. 新建 GitHub 仓库，例如 `tokamak-ray-tracing`。
2. 上传本文件夹内全部文件，保持 `.streamlit/config.toml` 的目录结构，也保留 `packages.txt`。
3. 打开 Streamlit Community Cloud，选择该 GitHub 仓库。
4. Main file path 填写：`app.py`。
5. 点击 Deploy。部署完成后会生成 `https://<你的应用名>.streamlit.app` 链接。

## 建议展示方式

答辩演示时建议先使用“标准演示参数”，说明一维剖面和传播判据；再切换到“低频/高密度：更容易截止反射”，展示截止/反射现象；最后使用“导出与部署”页面说明程序可以保存结果并部署为在线网页。
