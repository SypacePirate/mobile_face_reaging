package com.example.reaging

import android.graphics.Bitmap
import android.net.Uri
import android.os.Bundle
import android.util.Log
import android.widget.Toast
import androidx.activity.result.contract.ActivityResultContracts
import androidx.appcompat.app.AppCompatActivity
import com.example.reaging.databinding.ActivityMainBinding
import org.pytorch.LiteModuleLoader
import org.pytorch.Module
class MainActivity : AppCompatActivity() {

    private lateinit var binding: ActivityMainBinding
    private var module: Module? = null

    private val PATCH = 256
    private val STRIDE = 192

    private val pickImage =
        registerForActivityResult(ActivityResultContracts.GetContent()) { uri: Uri? ->
            if (uri != null) {
                runCatching { runModelOnUri(uri) }
                    .onFailure { e ->
                        Log.e("Reaging", "runModelOnUri failed", e)
                        Toast.makeText(this, "Inference Failed: ${e.javaClass.simpleName}", Toast.LENGTH_LONG).show()
                    }
            }
        }

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        binding = ActivityMainBinding.inflate(layoutInflater)
        setContentView(binding.root)

        binding.btnPick.setOnClickListener {
            ensureModelLoadedOrShowError() ?: return@setOnClickListener
            pickImage.launch("image/*")
        }
    }

    private fun ensureModelLoadedOrShowError(): Module? {
        val cached = module
        if (cached != null) return cached
        return try {
            val modelPath = AssetLoader.assetFilePath(this, "face_reaging.ptl")
            val m = LiteModuleLoader.load(modelPath)
            module = m
            m
        } catch (e: Throwable) {
            Log.e("Reaging", "Load .ptl failed", e)
            Toast.makeText(this, "模型加载失败(检查 assets/face_reaging.ptl)", Toast.LENGTH_LONG).show()
            null
        }
    }

    private fun runModelOnUri(uri: Uri) {
        val m = module ?: throw IllegalStateException("model not loaded")

        val bmpDecoded = ImageUtils.decodeDownsampled(this, uri, maxSide = 2048)

        val src = bmpDecoded.copy(Bitmap.Config.ARGB_8888, false)

        val outBmp = PatchProcessor.inferTiled(
            module = m,
            bitmap = src,
            patchSize = PATCH,
            stride = STRIDE,
            currAge = 0f,
            tgtAge = 90f
        )

        binding.imgResult.setImageBitmap(outBmp)
    }
}
