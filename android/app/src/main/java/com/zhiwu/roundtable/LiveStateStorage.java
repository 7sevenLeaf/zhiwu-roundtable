package com.zhiwu.roundtable;

import android.security.keystore.KeyGenParameterSpec;
import android.security.keystore.KeyProperties;
import android.util.AtomicFile;
import com.getcapacitor.JSObject;
import com.getcapacitor.Plugin;
import com.getcapacitor.PluginCall;
import com.getcapacitor.PluginMethod;
import com.getcapacitor.annotation.CapacitorPlugin;
import java.io.File;
import java.io.FileNotFoundException;
import java.io.FileOutputStream;
import java.nio.ByteBuffer;
import java.nio.charset.StandardCharsets;
import java.security.GeneralSecurityException;
import java.security.KeyStore;
import javax.crypto.Cipher;
import javax.crypto.KeyGenerator;
import javax.crypto.SecretKey;
import javax.crypto.spec.GCMParameterSpec;
import org.json.JSONObject;

@CapacitorPlugin(name = "LiveStateStorage")
public class LiveStateStorage extends Plugin {
    private static final String KEY_STORE = "AndroidKeyStore";
    private static final String KEY_ALIAS = "zhiwu-live-record-v1";
    private static final String CIPHER = "AES/GCM/NoPadding";

    private AtomicFile stateFile() {
        return new AtomicFile(new File(getContext().getNoBackupFilesDir(), "zhiwu-live-v1.bin"));
    }

    private SecretKey key() throws Exception {
        KeyStore store = KeyStore.getInstance(KEY_STORE);
        store.load(null);
        if (store.containsAlias(KEY_ALIAS)) {
            return (SecretKey) store.getKey(KEY_ALIAS, null);
        }
        KeyGenerator generator = KeyGenerator.getInstance(KeyProperties.KEY_ALGORITHM_AES, KEY_STORE);
        generator.init(new KeyGenParameterSpec.Builder(
            KEY_ALIAS, KeyProperties.PURPOSE_ENCRYPT | KeyProperties.PURPOSE_DECRYPT
        ).setBlockModes(KeyProperties.BLOCK_MODE_GCM)
            .setEncryptionPaddings(KeyProperties.ENCRYPTION_PADDING_NONE)
            .setKeySize(256)
            .build());
        return generator.generateKey();
    }

    @PluginMethod
    public synchronized void read(PluginCall call) {
        try {
            ByteBuffer packet = ByteBuffer.wrap(stateFile().readFully());
            int ivSize = packet.getInt();
            if (ivSize != 12 || packet.remaining() < ivSize + 16) {
                throw new GeneralSecurityException("Invalid storage envelope");
            }
            byte[] iv = new byte[ivSize];
            packet.get(iv);
            byte[] ciphertext = new byte[packet.remaining()];
            packet.get(ciphertext);
            Cipher cipher = Cipher.getInstance(CIPHER);
            cipher.init(Cipher.DECRYPT_MODE, key(), new GCMParameterSpec(128, iv));
            JSObject result = new JSObject();
            result.put("value", new String(cipher.doFinal(ciphertext), StandardCharsets.UTF_8));
            call.resolve(result);
        } catch (FileNotFoundException missing) {
            JSObject result = new JSObject();
            result.put("value", JSONObject.NULL);
            call.resolve(result);
        } catch (Exception failure) {
            call.reject("Unable to read live state", "LIVE_STORAGE_READ");
        }
    }

    @PluginMethod
    public synchronized void write(PluginCall call) {
        String value = call.getString("value");
        if (value == null) {
            call.reject("Live state is required", "LIVE_STORAGE_WRITE");
            return;
        }
        AtomicFile target = stateFile();
        FileOutputStream output = null;
        try {
            Cipher cipher = Cipher.getInstance(CIPHER);
            cipher.init(Cipher.ENCRYPT_MODE, key());
            byte[] iv = cipher.getIV();
            byte[] ciphertext = cipher.doFinal(value.getBytes(StandardCharsets.UTF_8));
            byte[] packet = ByteBuffer.allocate(Integer.BYTES + iv.length + ciphertext.length)
                .putInt(iv.length).put(iv).put(ciphertext).array();
            output = target.startWrite();
            output.write(packet);
            output.getFD().sync();
            target.finishWrite(output);
            output = null;
            call.resolve();
        } catch (Exception failure) {
            if (output != null) target.failWrite(output);
            call.reject("Unable to persist live state", "LIVE_STORAGE_WRITE");
        }
    }

    @PluginMethod
    public synchronized void clear(PluginCall call) {
        stateFile().delete();
        call.resolve();
    }
}
