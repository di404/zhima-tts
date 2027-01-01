# 芝麻 TTS

超小的中文语音合成，语音模型最小只有 248 字节，在浏览器里就能离线运行。

**[在线体验](https://di404.github.io/zhima-tts/)**

想要更自然的声音，可以看看它的姊妹项目[绿豆 TTS](https://github.com/di404/lvdou-tts)，模型大小 89 KB。

## 语音模型

| 文件 | 大小 | 特点 |
|---|---:|---|
| [zhima-voice-2kb.k2fn](models/zhima-voice-2kb.k2fn) | 2,044 字节 | 音质最好 |
| [zhima-voice-754b.a5v2](models/zhima-voice-754b.a5v2) | 765 字节 | 轻量平衡 |
| [zhima-voice-500b.a5hf](models/zhima-voice-500b.a5hf) | 500 字节 | 极限压缩 |
| [zhima-voice-252b.a26](models/zhima-voice-252b.a26) | 248 字节 | 体积最小 |

语音模型负责把拼音变成声音。汉字转拼音由另一个 10 KB 的模型完成，它能处理多音字、变调、数字、百分数和常见英文缩写。

## 在本地打开网页

```bash
python3 -m http.server 8080 -d web
```

然后访问 http://127.0.0.1:8080 。

## 在命令行使用

先编译，需要支持 C++20 的编译器：

```bash
make native
```

输入汉字：

```bash
./zhima-tts --g2p ./zhima-g2p models/zhima-g2p-10kb.zg2u models/zhima-voice-2kb.k2fn "早上好，今天天气真不错。" out.wav
```

也可以直接输入拼音，数字 1 到 4 表示四声，5 表示轻声：

```bash
./zhima-tts models/zhima-voice-2kb.k2fn "zao3 shang4 hao3" out.wav
```

换用其他语音模型时，替换命令里的模型文件即可。

## 致谢

架构参考了 [awa-tts](https://github.com/sizumita/awa-tts)，语音模型使用标贝 BZNSYP 语料训练。

## 许可证

源码及相关文档采用 [MIT 许可证](LICENSE)。语音模型、拼音模型及其网页副本不属于 MIT 授权范围，详见 [模型授权说明](MODEL_LICENSE.md)。语音模型基于标贝 BZNSYP 语料训练，暂限非商业用途。
