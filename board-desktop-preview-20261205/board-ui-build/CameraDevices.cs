using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

internal sealed class CameraDevice
{
    internal readonly string Id;
    internal readonly string Name;

    internal CameraDevice(string id, string name)
    {
        Id = id;
        Name = name;
    }

    public override string ToString() { return Name; }
}

internal static class CameraDevices
{
    private static readonly Guid DeviceEnumerator = new Guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86");
    private static readonly Guid VideoInput = new Guid("860BB310-5D01-11D0-BD3B-00A0C911CE86");

    internal static List<CameraDevice> GetDevices()
    {
        var devices = new List<CameraDevice>();
        object factory = null;
        IEnumMoniker enumerator = null;
        try
        {
            factory = Activator.CreateInstance(Type.GetTypeFromCLSID(DeviceEnumerator, true));
            Guid category = VideoInput;
            int result = ((ICreateDevEnum)factory).CreateClassEnumerator(ref category, out enumerator, 0);
            if (result == 1) return devices;
            if (result != 0 || enumerator == null) return null;

            var item = new IMoniker[1];
            while (enumerator.Next(1, item, IntPtr.Zero) == 0)
            {
                object storage = null;
                string name = "摄像头 " + (devices.Count + 1);
                string id = null;
                try
                {
                    Guid bagId = typeof(IPropertyBag).GUID;
                    item[0].BindToStorage(null, null, ref bagId, out storage);
                    var bag = (IPropertyBag)storage;
                    object path;
                    if (bag.Read("DevicePath", out path, IntPtr.Zero) == 0)
                        id = path as string;
                    object friendlyName;
                    if (bag.Read("FriendlyName", out friendlyName, IntPtr.Zero) == 0
                        && friendlyName is string && !String.IsNullOrWhiteSpace((string)friendlyName))
                        name = (string)friendlyName;
                }
                catch (COMException) { }
                finally
                {
                    if (storage != null) Marshal.ReleaseComObject(storage);
                    Marshal.ReleaseComObject(item[0]);
                }
                // Some virtual cameras do not expose DevicePath.
                if (String.IsNullOrEmpty(id))
                    id = name + "#" + devices.FindAll(device => device.Name == name).Count;
                devices.Add(new CameraDevice(id, name));
            }
        }
        catch (COMException) { return null; }
        finally
        {
            if (enumerator != null) Marshal.ReleaseComObject(enumerator);
            if (factory != null) Marshal.ReleaseComObject(factory);
        }
        return devices;
    }

    [ComImport, Guid("29840822-5B84-11D0-BD3B-00A0C911CE86"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface ICreateDevEnum
    {
        [PreserveSig]
        int CreateClassEnumerator(ref Guid category, out IEnumMoniker enumerator, int flags);
    }

    [ComImport, Guid("55272A00-42CB-11CE-8135-00AA004BB851"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IPropertyBag
    {
        [PreserveSig]
        int Read([MarshalAs(UnmanagedType.LPWStr)] string name,
            [MarshalAs(UnmanagedType.Struct)] out object value, IntPtr errorLog);
    }
}

