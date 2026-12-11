using System;
using System.Collections.Generic;
using System.Runtime.InteropServices;
using System.Runtime.InteropServices.ComTypes;

internal static class CameraDevices
{
	[ComImport]
	[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
	[Guid("29840822-5B84-11D0-BD3B-00A0C911CE86")]
	private interface ICreateDevEnum
	{
		[PreserveSig]
		int CreateClassEnumerator(ref Guid category, out IEnumMoniker enumerator, int flags);
	}

	[ComImport]
	[Guid("55272A00-42CB-11CE-8135-00AA004BB851")]
	[InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
	private interface IPropertyBag
	{
		[PreserveSig]
		int Read([MarshalAs(UnmanagedType.LPWStr)] string name, [MarshalAs(UnmanagedType.Struct)] out object value, IntPtr errorLog);
	}

	private static readonly Guid DeviceEnumerator = new Guid("62BE5D10-60EB-11D0-BD3B-00A0C911CE86");

	private static readonly Guid VideoInput = new Guid("860BB310-5D01-11D0-BD3B-00A0C911CE86");

	internal static List<CameraDevice> GetDevices()
	{
		List<CameraDevice> list = new List<CameraDevice>();
		object obj = null;
		IEnumMoniker enumerator = null;
		try
		{
			obj = Activator.CreateInstance(Type.GetTypeFromCLSID(DeviceEnumerator, true));
			Guid category = VideoInput;
			switch (((ICreateDevEnum)obj).CreateClassEnumerator(ref category, out enumerator, 0))
			{
			case 1:
				return list;
			case 0:
				if (enumerator != null)
				{
					IMoniker[] array = new IMoniker[1];
					while (enumerator.Next(1, array, IntPtr.Zero) == 0)
					{
						object ppvObj = null;
						string name = "摄像头 " + (list.Count + 1);
						string text = null;
						try
						{
							Guid riid = typeof(IPropertyBag).GUID;
							array[0].BindToStorage(null, null, ref riid, out ppvObj);
							IPropertyBag propertyBag = (IPropertyBag)ppvObj;
							object value;
							if (propertyBag.Read("DevicePath", out value, IntPtr.Zero) == 0)
							{
								text = value as string;
							}
							object value2;
							if (propertyBag.Read("FriendlyName", out value2, IntPtr.Zero) == 0 && value2 is string && !string.IsNullOrWhiteSpace((string)value2))
							{
								name = (string)value2;
							}
						}
						catch (COMException)
						{
						}
						finally
						{
							if (ppvObj != null)
							{
								Marshal.ReleaseComObject(ppvObj);
							}
							Marshal.ReleaseComObject(array[0]);
						}
						if (string.IsNullOrEmpty(text))
						{
							text = name + "#" + list.FindAll((CameraDevice device) => device.Name == name).Count;
						}
						list.Add(new CameraDevice(text, name));
					}
					return list;
				}
				goto default;
			default:
				return null;
			}
		}
		catch (COMException)
		{
			return null;
		}
		finally
		{
			if (enumerator != null)
			{
				Marshal.ReleaseComObject(enumerator);
			}
			if (obj != null)
			{
				Marshal.ReleaseComObject(obj);
			}
		}
	}
}
