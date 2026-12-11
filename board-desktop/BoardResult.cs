internal sealed class BoardResult
{
	public string serial { get; set; }

	public string version { get; set; }

	public string checkpoint { get; set; }

	public double milliseconds { get; set; }

	public double boardCommandMilliseconds { get; set; }

	public Candidate[] candidates { get; set; }
}
