internal sealed class CameraDevice
{
	internal readonly string Id;

	internal readonly string Name;

	internal CameraDevice(string id, string name)
	{
		Id = id;
		Name = name;
	}

	public override string ToString()
	{
		return Name;
	}
}
