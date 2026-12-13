using System;
using System.ComponentModel;
using System.Runtime.InteropServices;
using System.Text;
using System.Text.RegularExpressions;

internal static class WindowsUsb
{
    [StructLayout(LayoutKind.Sequential)] private struct DeviceInfo
    {
        internal int Size;
        internal Guid ClassGuid;
        internal uint DevInst;
        internal IntPtr Reserved;
    }
    [DllImport("setupapi.dll",CharSet=CharSet.Unicode,SetLastError=true)]
    private static extern IntPtr SetupDiGetClassDevsW(IntPtr classGuid,string enumerator,IntPtr parent,uint flags);
    [DllImport("setupapi.dll",SetLastError=true)]
    private static extern bool SetupDiEnumDeviceInfo(IntPtr devices,uint index,ref DeviceInfo info);
    [DllImport("setupapi.dll",CharSet=CharSet.Unicode,SetLastError=true)]
    private static extern bool SetupDiGetDeviceInstanceIdW(IntPtr devices,ref DeviceInfo info,StringBuilder text,uint size,out uint needed);
    [DllImport("setupapi.dll",CharSet=CharSet.Unicode,SetLastError=true)]
    private static extern bool SetupDiGetDeviceRegistryPropertyW(IntPtr devices,ref DeviceInfo info,uint property,out uint type,byte[] data,uint size,out uint needed);
    [DllImport("setupapi.dll")] private static extern bool SetupDiDestroyDeviceInfoList(IntPtr devices);
    [DllImport("cfgmgr32.dll")] private static extern uint CM_Get_DevNode_Status(out uint status,out uint problem,uint instance,uint flags);
    private static string Property(IntPtr devices,ref DeviceInfo info,uint property)
    {
        uint type,needed;var data=new byte[8192];
        return SetupDiGetDeviceRegistryPropertyW(devices,ref info,property,out type,data,(uint)data.Length,out needed)?Encoding.Unicode.GetString(data,0,(int)Math.Min(needed,(uint)data.Length)).TrimEnd('\0'):"";
    }
    internal static UsbInventory Read()
    {
        var result=new UsbInventory();IntPtr devices=IntPtr.Zero;
        try
        {
            devices=SetupDiGetClassDevsW(IntPtr.Zero,"USB",IntPtr.Zero,0x2|0x4);
            if(devices==new IntPtr(-1))throw new Win32Exception(Marshal.GetLastWin32Error());
            for(uint i=0;;i++)
            {
                var info=new DeviceInfo{Size=Marshal.SizeOf(typeof(DeviceInfo))};
                if(!SetupDiEnumDeviceInfo(devices,i,ref info))
                {
                    int error=Marshal.GetLastWin32Error();if(error==259)break;throw new Win32Exception(error);
                }
                var id=new StringBuilder(1024);uint needed;SetupDiGetDeviceInstanceIdW(devices,ref info,id,(uint)id.Capacity,out needed);
                string name=Property(devices,ref info,12);if(name.Length==0)name=Property(devices,ref info,0);
                string service=Property(devices,ref info,4),hint=name+" "+id+" "+service;
                if(hint.IndexOf("VID_2207",StringComparison.OrdinalIgnoreCase)<0&&!Regex.IsMatch(hint,"luckfox|rockchip|rockusb|maskrom",RegexOptions.IgnoreCase))continue;
                uint status,problem;int errorCode=CM_Get_DevNode_Status(out status,out problem,info.DevInst,0)==0?(int)problem:0;
                result.Devices.Add(new UsbDevice{Name=name,Id=id.ToString(),Service=service,ErrorCode=errorCode});
            }
            result.Available=true;result.Note="已通过 Windows SetupAPI 查询当前存在的 USB 接口。";
        }
        catch(Exception error){result.Available=false;result.Note="Windows 原生 USB 查询不可用："+error.Message;}
        finally{if(devices!=IntPtr.Zero&&devices!=new IntPtr(-1))SetupDiDestroyDeviceInfoList(devices);}
        return result;
    }
}
