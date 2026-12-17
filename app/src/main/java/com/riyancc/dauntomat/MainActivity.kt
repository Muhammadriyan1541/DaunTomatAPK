package com.riyancc.dauntomat

import android.app.Activity
import android.content.Intent
import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.os.Bundle
import android.widget.*
import androidx.activity.ComponentActivity
import ai.onnxruntime.*
import java.nio.FloatBuffer
import java.nio.ByteBuffer
import java.nio.ByteOrder
import kotlin.math.max
import kotlin.math.min

class MainActivity : ComponentActivity() {
    private val labels = listOf("Bacterial spot","Early blight","Healthy","Late blight","Leaf mold",
        "Mosaic virus","Septoria spot","Spider mites","Target spot","Yellow leaf curl")
    private val pickImage = 1001
    private lateinit var resultText: TextView
    private lateinit var preview: ImageView
    private var ortEnv: OrtEnvironment? = null
    private var ortSession: OrtSession? = null

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        val layout = LinearLayout(this).apply {
            orientation = LinearLayout.VERTICAL; setPadding(32,40,32,24)
        }
        val title = TextView(this).apply { text="Deteksi Penyakit Daun Tomat"; textSize=23f; setPadding(0,0,0,20) }
        preview = ImageView(this).apply { adjustViewBounds=true; scaleType=ImageView.ScaleType.FIT_CENTER; minimumHeight=380 }
        val button = Button(this).apply { text="Pilih Foto Daun Tomat" }
        resultText = TextView(this).apply { text="Pilih foto untuk memulai deteksi."; textSize=17f; setPadding(0,20,0,0) }
        layout.addView(title); layout.addView(preview, LinearLayout.LayoutParams(-1,0,1f)); layout.addView(button); layout.addView(resultText)
        setContentView(layout)
        button.setOnClickListener {
            val intent=Intent(Intent.ACTION_GET_CONTENT).apply { type="image/*" }
            startActivityForResult(Intent.createChooser(intent,"Pilih foto"),pickImage)
        }
        try {
            ortEnv=OrtEnvironment.getEnvironment()
            val modelBytes=assets.open("best.onnx").use { it.readBytes() }
            ortSession=ortEnv!!.createSession(modelBytes, OrtSession.SessionOptions())
        } catch (e: Exception) { resultText.text="Model gagal dimuat: ${e.message}" }
    }

    @Deprecated("Deprecated in Java")
    override fun onActivityResult(requestCode:Int,resultCode:Int,data:Intent?) {
        super.onActivityResult(requestCode,resultCode,data)
        if(requestCode==pickImage && resultCode==Activity.RESULT_OK) {
            val uri=data?.data ?: return
            val bitmap=contentResolver.openInputStream(uri)?.use { BitmapFactory.decodeStream(it) } ?: return
            preview.setImageBitmap(bitmap)
            resultText.text="Memproses gambar..."
            Thread {
                try {
                    val prediction=predict(bitmap)
                    runOnUiThread { resultText.text="Hasil: ${prediction.first}\nConfidence: ${"%.1f".format(prediction.second*100)}%" }
                } catch(e:Exception) { runOnUiThread { resultText.text="Prediksi gagal: ${e.message}" } }
            }.start()
        }
    }

    private fun predict(source:Bitmap):Pair<String,Float> {
        val session=ortSession ?: error("Sesi model belum tersedia")
        val resized=Bitmap.createScaledBitmap(source,640,640,true)
        val input=FloatArray(1*3*640*640)
        var p=0
        for(c in 0..2) for(y in 0 until 640) for(x in 0 until 640) {
            val pixel=resized.getPixel(x,y)
            val v=when(c){0->android.graphics.Color.red(pixel);1->android.graphics.Color.green(pixel);else->android.graphics.Color.blue(pixel)}
            input[p++]=v/255.0f
        }
        val tensor=OnnxTensor.createTensor(ortEnv, FloatBuffer.wrap(input), longArrayOf(1,3,640,640))
        tensor.use {
            val output=session.run(mapOf(session.inputNames.first() to tensor))
            output.use {
                val raw=output[0].value as Array<*>
                val matrix=raw[0] as Array<FloatArray>
                // Ultralytics YOLOv8 export layout: [1, 4 + classCount, candidateCount]
                val classCount=labels.size
                var bestScore=0f; var bestClass=0
                for(i in matrix[0].indices) {
                    var cls=0; var score=0f
                    for(c in 0 until classCount) {
                        val s=matrix[4+c][i]
                        if(s>score){score=s;cls=c}
                    }
                    if(score>bestScore){bestScore=score;bestClass=cls}
                }
                return Pair(labels[bestClass],bestScore)
            }
        }
    }
}