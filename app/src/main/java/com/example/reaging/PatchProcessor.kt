package com.example.reaging

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Rect
import org.pytorch.IValue
import org.pytorch.Module
import org.pytorch.Tensor
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.PI


object PatchProcessor {

    private fun hanning2D(patchSize: Int, edge: Int): FloatArray {
        fun hann1D(n: Int, e: Int): FloatArray {
            val w = FloatArray(n)
            for (i in 0 until n) {
                val t = when {
                    i < e -> (1 - cos(PI * i / e)).toFloat() / 2f
                    i >= n - e -> (1 - cos(PI * (n - 1 - i) / e)).toFloat() / 2f
                    else -> 1f
                }
                w[i] = t
            }
            return w
        }
        val w1 = hann1D(patchSize, edge)
        val w = FloatArray(patchSize * patchSize)
        var k = 0
        for (y in 0 until patchSize) {
            for (x in 0 until patchSize) {
                w[k++] = w1[x] * w1[y]
            }
        }
        return w
    }

    /**
     * 大图推理：滑窗分块 + 模型前向 + 加权融合
     * @param module  LiteModuleLoader.load 的 Module
     * @param bitmap  输入 Bitmap（ARGB_8888）
     * @param patchSize  每块尺寸（如 256）
     * @param stride     滑动步长（如 192，即 25% 重叠）
     * @param currAge    当前年龄（固定给 0f 也可）
     * @param tgtAge     目标年龄（固定 90f）
     */
    fun inferTiled(
        module: Module,
        bitmap: Bitmap,
        patchSize: Int = 256,
        stride: Int = 192,
        currAge: Float = 0f,
        tgtAge: Float = 90f,
    ): Bitmap {
        require(bitmap.config == Bitmap.Config.ARGB_8888) { "Expect ARGB_8888" }

        val W = bitmap.width
        val H = bitmap.height

        // 输出累加器（CHW），和权重和（防止重叠处重复加）
        val accR = FloatArray(W * H)
        val accG = FloatArray(W * H)
        val accB = FloatArray(W * H)
        val accW = FloatArray(W * H)

        // 预计算权重（边缘 feather 宽度设置为 patchSize/8，可按需调整）
        val weight = hanning2D(patchSize, edge = patchSize / 8)

        // 计算滑窗起点
        val nx = max(1, ceil((W - patchSize) / stride.toFloat()).toInt() + 1)
        val ny = max(1, ceil((H - patchSize) / stride.toFloat()).toInt() + 1)

        // 复用的像素缓冲
        val patchPixels = IntArray(patchSize * patchSize)

        // 逐块处理
        for (iy in 0 until ny) {
            val y0 = min(iy * stride, H - patchSize).coerceAtLeast(0)
            for (ix in 0 until nx) {
                val x0 = min(ix * stride, W - patchSize).coerceAtLeast(0)

                // 从原图裁一块 patch（尽量复用内存）
                val patch = Bitmap.createBitmap(bitmap, x0, y0, patchSize, patchSize)

                // patch → Tensor (1,3,P,P)
                val tin = ImageUtils.bitmapToCHWFloatTensor(patch)

                val currAgeT = Tensor.fromBlob(floatArrayOf(currAge), longArrayOf(1))
                val tgtAgeT  = Tensor.fromBlob(floatArrayOf(tgtAge),  longArrayOf(1))

                // 前向：输出同尺寸
                val tout = module.forward(
                    IValue.from(tin),
                    IValue.from(currAgeT),
                    IValue.from(tgtAgeT)
                ).toTensor()

                // Tensor → FloatArray（CHW）
                val data = tout.dataAsFloatArray
                val C = 3; val P = patchSize
                val plane = P * P
                var oR = 0
                var oG = plane
                var oB = plane * 2

                // 加权累加到全图
                var wIdx = 0
                for (py in 0 until P) {
                    val gy = y0 + py
                    val row = gy * W
                    for (px in 0 until P) {
                        val gx = x0 + px
                        val idx = row + gx
                        val w = weight[wIdx++]
                        accR[idx] += data[oR++] * w
                        accG[idx] += data[oG++] * w
                        accB[idx] += data[oB++] * w
                        accW[idx] += w
                    }
                }

                patch.recycle()
            }
        }

        val outPixels = IntArray(W * H)
        for (i in 0 until W * H) {
            val rw = if (accW[i] > 1e-6f) accR[i] / accW[i] else 0f
            val gw = if (accW[i] > 1e-6f) accG[i] / accW[i] else 0f
            val bw = if (accW[i] > 1e-6f) accB[i] / accW[i] else 0f
            val r = (rw.coerceIn(0f, 1f) * 255f).toInt()
            val g = (gw.coerceIn(0f, 1f) * 255f).toInt()
            val b = (bw.coerceIn(0f, 1f) * 255f).toInt()
            outPixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        return Bitmap.createBitmap(outPixels, W, H, Bitmap.Config.ARGB_8888)
    }
}
