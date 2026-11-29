package nie.translator.seamless;

import android.app.ActivityManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.os.BatteryManager;
import android.os.Build;
import android.os.PowerManager;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileReader;
import java.util.Locale;

/** Best-effort device-condition snapshots; never changes benchmark scheduling. */
final class DeviceDiagnostics {
    private static volatile Context app;
    private DeviceDiagnostics() {}
    static void configure(Context context) { app=context.getApplicationContext(); }

    // Persist only the most recent stage so a native abort or system kill
    // can be investigated after reopening. No RAM threshold or abort policy.
    private static final String RUN_PREFS="fp16_run_diagnostic";
    static void checkpoint(String phase){
        Context c=app;if(c==null)return;
        try{
            ActivityManager am=(ActivityManager)c.getSystemService(Context.ACTIVITY_SERVICE);
            ActivityManager.MemoryInfo m=new ActivityManager.MemoryInfo();
            if(am!=null){am.getMemoryInfo(m);phase+=String.format(Locale.US," | available RAM %.0f MiB | lowMemory=%s",m.availMem/1048576.0,m.lowMemory);}
            android.util.Log.i("SeamlessFP16Encoder",phase);
            c.getSharedPreferences(RUN_PREFS,Context.MODE_PRIVATE).edit().putString("last_phase",phase).putLong("time",System.currentTimeMillis()).commit();
        }catch(Exception e){android.util.Log.w("SeamlessFP16Encoder","checkpoint unavailable",e);}
    }
    static void completed(){
        Context c=app;if(c!=null)c.getSharedPreferences(RUN_PREFS,Context.MODE_PRIVATE).edit().clear().apply();
    }
    static String interruptedRun(){
        Context c=app;if(c==null)return "";
        android.content.SharedPreferences p=c.getSharedPreferences(RUN_PREFS,Context.MODE_PRIVATE);
        String last=p.getString("last_phase","");
        if(last.isEmpty())return "";
        String result="Previous FP16 run did not record completion. Last checkpoint: "+last;
        if(Build.VERSION.SDK_INT>=30)try{
            ActivityManager am=(ActivityManager)c.getSystemService(Context.ACTIVITY_SERVICE);
            if(am!=null)for(android.app.ApplicationExitInfo e:am.getHistoricalProcessExitReasons(null,0,5)){
                if(e.getTimestamp()>=p.getLong("time",0)&&e.getPid()!=android.os.Process.myPid()){
                    result+="\nAndroid process exit: reason="+e.getReason()+" ("+e.getDescription()+"), PSS="+(e.getPss()/1024)+" MiB, RSS="+(e.getRss()/1024)+" MiB";
                    break;
                }
            }
        }catch(Exception ignored){}
        return result;
    }

    static String snapshot(String phase) {
        StringBuilder out=new StringBuilder(256);
        out.append(phase).append(": ");
        Context c=app;
        if(c==null)return out.append("context unavailable").toString();
        try {
            ActivityManager am=(ActivityManager)c.getSystemService(Context.ACTIVITY_SERVICE);
            ActivityManager.MemoryInfo mi=new ActivityManager.MemoryInfo();
            if(am!=null){
                am.getMemoryInfo(mi);
                out.append(String.format(Locale.US,"RAM available %.0f/%.0f MiB, threshold %.0f MiB, lowMemory=%s; ",
                    mi.availMem/1048576.0,mi.totalMem/1048576.0,mi.threshold/1048576.0,mi.lowMemory));
            }
        } catch(Exception e) { out.append("RAM telemetry unavailable; "); }

        try {
            PowerManager pm=(PowerManager)c.getSystemService(Context.POWER_SERVICE);
            if(pm!=null){
                out.append("powerSave=").append(pm.isPowerSaveMode());
                if(Build.VERSION.SDK_INT>=29)out.append(", thermal=").append(thermalName(pm.getCurrentThermalStatus()));
                if(Build.VERSION.SDK_INT>=30){
                    try {
                        float h=pm.getThermalHeadroom(10);
                        out.append(String.format(Locale.US,", thermalHeadroom10s=%s",Float.isFinite(h)?String.format(Locale.US,"%.3f",h):"unavailable"));
                    } catch(Exception ignored) { out.append(", thermalHeadroom10s=unavailable"); }
                }
                out.append("; ");
            }
        } catch(Exception e) { out.append("power/thermal telemetry unavailable; "); }

        try {
            Intent battery=c.registerReceiver(null,new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
            if(battery!=null){
                int temp=battery.getIntExtra(BatteryManager.EXTRA_TEMPERATURE,Integer.MIN_VALUE);
                int level=battery.getIntExtra(BatteryManager.EXTRA_LEVEL,-1);
                int scale=battery.getIntExtra(BatteryManager.EXTRA_SCALE,-1);
                int status=battery.getIntExtra(BatteryManager.EXTRA_STATUS,-1);
                out.append("battery=").append(level>=0&&scale>0?(100*level/scale)+"%":"unknown");
                if(temp!=Integer.MIN_VALUE)out.append(String.format(Locale.US,", batteryTemp=%.1fC",temp/10.0));
                out.append(", charging=").append(status==BatteryManager.BATTERY_STATUS_CHARGING||status==BatteryManager.BATTERY_STATUS_FULL).append("; ");
            }
        } catch(Exception e) { out.append("battery telemetry unavailable; "); }

        StringBuilder freq=new StringBuilder();
        for(int cpu=0;cpu<8;cpu++){
            String value=readOneLine("/sys/devices/system/cpu/cpu"+cpu+"/cpufreq/scaling_cur_freq");
            if(value!=null){
                try{
                    long khz=Long.parseLong(value.trim());
                    if(freq.length()>0)freq.append(',');
                    freq.append(cpu).append(':').append(String.format(Locale.US,"%.0f",khz/1000.0)).append("MHz");
                }catch(NumberFormatException ignored){}
            }
        }
        out.append("CPU current frequencies [core:MHz]=").append(freq.length()==0?"unavailable":freq);
        return out.toString();
    }

    private static String readOneLine(String path){
        File f=new File(path);
        if(!f.canRead())return null;
        try(BufferedReader r=new BufferedReader(new FileReader(f))){return r.readLine();}
        catch(Exception ignored){return null;}
    }

    private static String thermalName(int status){
        switch(status){
            case 0:return "NONE";
            case 1:return "LIGHT";
            case 2:return "MODERATE";
            case 3:return "SEVERE";
            case 4:return "CRITICAL";
            case 5:return "EMERGENCY";
            case 6:return "SHUTDOWN";
            default:return "UNKNOWN("+status+")";
        }
    }
}
