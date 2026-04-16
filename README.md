# TensorFlow.js + MediaPipe 视频全身扣像 Demo

这是一个纯前端 demo，使用 TensorFlow.js 和 MediaPipe 在浏览器里对本地视频做人像分割，并导出处理后的视频。

## 功能

- 导入本地视频文件
- 实时预览扣像后的画面
- 调整背景颜色、边缘柔化、分割阈值
- 生成并播放处理后的视频
- 下载导出结果（`webm`）

## 运行方式

因为浏览器需要通过 HTTP 加载 ES Module 和模型资源，建议在当前目录启动一个本地静态服务器，例如：

```bash
python3 -m http.server 4173
```

然后打开：

```text
http://localhost:4173
```

## 说明

- 模型使用的是 `@tensorflow-models/body-segmentation`，底层 runtime 选用了 MediaPipe Selfie Segmentation。
- 该方案适合做人像主体抠出和背景替换；对于复杂遮挡、多人精细边缘、发丝级 matting，效果会受源视频质量影响。
- 导出格式默认是 `webm`，以兼容浏览器中的 `MediaRecorder`。
