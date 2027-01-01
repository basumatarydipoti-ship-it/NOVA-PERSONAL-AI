package com.nova.screencontrol

import android.security.keystore.KeyGenParameterSpec
import android.security.keystore.KeyProperties
import java.io.File
import java.nio.ByteBuffer
import java.security.KeyStore
import javax.crypto.Cipher
import javax.crypto.KeyGenerator
import javax.crypto.SecretKey
import javax.crypto.spec.GCMParameterSpec

object NovaFileCrypto {
    private const val KEY_ALIAS = "nova_workspace_aes_v1"
    private val MAGIC = byteArrayOf(0x4E, 0x4F, 0x56, 0x41, 0x01)
    private const val IV_SIZE = 12
    private const val TAG_BITS = 128

    @Synchronized
    private fun key(): SecretKey {
        val store = KeyStore.getInstance("AndroidKeyStore").apply { load(null) }
        (store.getKey(KEY_ALIAS, null) as? SecretKey)?.let { return it }
        val generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, "AndroidKeyStore")
        generator.init(
            KeyGenParameterSpec.Builder(
                KEY_ALIAS,
                KeyProperties.PURPOSE_ENCRYPT or KeyProperties.PURPOSE_DECRYPT
            ).setBlockModes(KeyProperties.BLOCK_MODE_GCM)
                .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
                .setRandomizedEncryptionRequired(true)
                .build()
        )
        return generator.generateKey()
    }

    fun isEncrypted(data: ByteArray): Boolean =
        data.size > MAGIC.size + IV_SIZE && data.copyOfRange(0, MAGIC.size).contentEquals(MAGIC)

    fun encrypt(plain: ByteArray): ByteArray {
        val cipher = Cipher.getInstance("AES/GCM/NoPadding")
        cipher.init(Cipher.ENCRYPT_MODE, key())
        val iv = cipher.iv
        val encrypted = cipher.doFinal(plain)
        return ByteBuffer.allocate(MAGIC.size + 1 + iv.size + encrypted.size)
            .put(MAGIC)
            .put(iv.size.toByte())
            .put(iv)
            .put(encrypted)
            .array()
    }

    fun decrypt(data: ByteArray): ByteArray {
        if (!isEncrypted(data)) return data
        try {
            val buffer = ByteBuffer.wrap(data)
            val magic = ByteArray(MAGIC.size)
            buffer.get(magic)
            val ivSize = buffer.get().toInt() and 0xff
            require(ivSize == IV_SIZE && buffer.remaining() > ivSize) { "Invalid encrypted file format." }
            val iv = ByteArray(ivSize)
            buffer.get(iv)
            val payload = ByteArray(buffer.remaining())
            buffer.get(payload)
            val cipher = Cipher.getInstance("AES/GCM/NoPadding")
            cipher.init(Cipher.DECRYPT_MODE, key(), GCMParameterSpec(TAG_BITS, iv))
            return cipher.doFinal(payload)
        } catch (error: Exception) {
            NovaSecurityManager.record("File integrity warning", "Encrypted file authentication failed.")
            NovaSecurityManager.recordSuspiciousAccess("Encrypted file failed its authentication check.")
            throw IllegalStateException("This file could not be decrypted. Its contents may be damaged or the device key is unavailable.", error)
        }
    }

    fun read(file: File): ByteArray {
        val stored = file.readBytes()
        if (isEncrypted(stored)) return decrypt(stored)
        write(file, stored)
        NovaSecurityManager.record("File encrypted", "An existing workspace file was protected at rest.")
        return stored
    }

    fun write(file: File, plain: ByteArray) {
        file.parentFile?.mkdirs()
        val encrypted = encrypt(plain)
        val temp = File(file.parentFile, file.name + ".nova-tmp")
        temp.writeBytes(encrypted)
        try {
            java.nio.file.Files.move(
                temp.toPath(),
                file.toPath(),
                java.nio.file.StandardCopyOption.REPLACE_EXISTING,
                java.nio.file.StandardCopyOption.ATOMIC_MOVE
            )
        } catch (error: Exception) {
            temp.delete()
            throw IllegalStateException("Could not finish saving the encrypted file safely.", error)
        }
    }
}
