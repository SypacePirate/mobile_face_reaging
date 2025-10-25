package com.example.reaging

import android.content.Context
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.net.Uri
import org.pytorch.Tensor
import kotlin.math.max
import kotlin.math.min

object ImageUtils {

    fun decodeDownsampled(ctx: Context, uri: Uri, maxSide: Int): Bitmap {
        val optsBounds = BitmapFactory.Options().apply { inJustDecodeBounds = true }
        ctx.contentResolver.openInputStream(uri).use { ins ->
            BitmapFactory.decodeStream(ins, null, optsBounds)
        }
        val srcW = optsBounds.outWidth
        val srcH = optsBounds.outHeight
        if (srcW <= 0 || srcH <= 0) {
            return uriToBitmap(ctx, uri)
        }

        var sample = 1
        val longSide = max(srcW, srcH)
        while (longSide / (sample * 2) >= maxSide) {
            sample *= 2
        }

        val opts = BitmapFactory.Options().apply {
            inSampleSize = sample
            inPreferredConfig = Bitmap.Config.ARGB_8888
        }
        return ctx.contentResolver.openInputStream(uri).use { ins ->
            BitmapFactory.decodeStream(ins, null, opts)!!
        }
    }

    fun uriToBitmap(ctx: Context, uri: Uri): Bitmap =
        ctx.contentResolver.openInputStream(uri).use { ins ->
            BitmapFactory.decodeStream(ins)!!
        }

    fun bitmapToCHWFloatTensor(bm: Bitmap): Tensor {
        require(bm.config == Bitmap.Config.ARGB_8888) { "Expect ARGB_8888 bitmap" }
        val w = bm.width
        val h = bm.height
        val data = FloatArray(1 * 3 * h * w)
        val pixels = IntArray(w * h)
        bm.getPixels(pixels, 0, w, 0, 0, w, h)

        var offsetR = 0
        var offsetG = h * w
        var offsetB = 2 * h * w

        // val meanR = 0f; val meanG = 0f; val meanB = 0f
        // val stdR = 1f;  val stdG = 1f;  val stdB = 1f

        for (y in 0 until h) {
            val rowBase = y * w
            for (x in 0 until w) {
                val c = pixels[rowBase + x]
                val r = ((c ushr 16) and 0xFF) / 255f
                val g = ((c ushr 8) and 0xFF) / 255f
                val b = (c and 0xFF) / 255f

                // data[offsetR++] = (r - meanR) / stdR
                // data[offsetG++] = (g - meanG) / stdG
                // data[offsetB++] = (b - meanB) / stdB

                data[offsetR++] = r
                data[offsetG++] = g
                data[offsetB++] = b
            }
        }
        return Tensor.fromBlob(data, longArrayOf(1, 3, h.toLong(), w.toLong()))
    }

    fun chwFloatTensorToBitmap(tensor: Tensor): Bitmap {
        val shape = tensor.shape()

        val n = shape[0].toInt()
        val c = shape[1].toInt()
        val h = shape[2].toInt()
        val w = shape[3].toInt()
        require(n == 1 && c == 3) { "Expect 1x3xHxW, got ${n}x${c}x${h}x${w}" }

        val data = tensor.dataAsFloatArray
        val pixels = IntArray(w * h)

        var offsetR = 0
        var offsetG = h * w
        var offsetB = 2 * h * w

        for (y in 0 until h) {
            val rowBase = y * w
            for (x in 0 until w) {
                val r = (data[offsetR++].coerceIn(0f, 1f) * 255f).toInt()
                val g = (data[offsetG++].coerceIn(0f, 1f) * 255f).toInt()
                val b = (data[offsetB++].coerceIn(0f, 1f) * 255f).toInt()
                pixels[rowBase + x] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
            }
        }
        return Bitmap.createBitmap(pixels, w, h, Bitmap.Config.ARGB_8888)
    }
}
