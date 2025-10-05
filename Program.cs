// Program.cs
using Azure.AI.OpenAI;
using Azure.Identity;
using Microsoft.Agents.AI;
using Microsoft.Agents.AI.Workflows;
using Microsoft.Extensions.AI;
using OpenAI;
using System;
using System.Collections.Generic;
using System.Linq;
using System.Text;
using System.Threading.Tasks;

internal class Program
{
    private static async Task Main()
    {
        Console.WriteLine("=== Azure OpenAI Translation Workflow ===\n");
        Console.WriteLine("Running translation workflow...\n");

        // 1) Create three agents (your preferred init style)
        AIAgent frenchAgent = new AzureOpenAIClient(
            new Uri("https://myaiserviceluiscoco.openai.azure.com/"),
            new AzureCliCredential())
            .GetChatClient("gpt-4o-mini")
            .CreateAIAgent(instructions: "Translate any input text into French.", name: "FrenchTranslator");

        AIAgent spanishAgent = new AzureOpenAIClient(
            new Uri("https://myaiserviceluiscoco.openai.azure.com/"),
            new AzureCliCredential())
            .GetChatClient("gpt-4o-mini")
            .CreateAIAgent(instructions: "Translate French into Spanish.", name: "SpanishTranslator");

        AIAgent englishAgent = new AzureOpenAIClient(
            new Uri("https://myaiserviceluiscoco.openai.azure.com/"),
            new AzureCliCredential())
            .GetChatClient("gpt-4o-mini")
            .CreateAIAgent(instructions: "Translate Spanish into English.", name: "EnglishTranslator");

        // 2) Build a sequential workflow (French -> Spanish -> English)
        var workflow = new WorkflowBuilder(frenchAgent)
            .AddEdge(frenchAgent, spanishAgent)
            .AddEdge(spanishAgent, englishAgent)
            .Build();

        // 3) Try STREAMING first
        var buffers = new Dictionary<string, StringBuilder>(StringComparer.Ordinal);
        var idToLabel = new Dictionary<string, string>(StringComparer.Ordinal);
        var labelOrder = new Queue<string>(new[] { "French", "Spanish", "English" });

        var streamedAnyText = false;
        try
        {
            var run = await InProcessExecution.StreamAsync(
                workflow,
                new ChatMessage(ChatRole.User, "Hello world! This is a workflow translation test.")
            );

            await run.TrySendMessageAsync(new TurnToken(emitEvents: true));

            await foreach (WorkflowEvent evt in run.WatchStreamAsync().ConfigureAwait(false))
            {
                if (evt is AgentRunUpdateEvent upd)
                {
                    // Map executor ids in first-seen order -> French/Spanish/English
                    if (!idToLabel.ContainsKey(upd.ExecutorId) && labelOrder.Count > 0)
                        idToLabel[upd.ExecutorId] = labelOrder.Dequeue();

                    if (!buffers.TryGetValue(upd.ExecutorId, out var sb))
                        buffers[upd.ExecutorId] = sb = new StringBuilder();

                    // Some builds put tokens as strings; others as structured deltas.
                    if (upd.Data is string token && !string.IsNullOrEmpty(token))
                    {
                        sb.Append(token);
                        streamedAnyText = true;
                    }
                }
            }
        }
        catch
        {
            // If streaming isn't available on this build, we'll fall back below.
        }

        // 4) If streaming gave nothing, FALL BACK to simple sequential runs
        string frenchOut = string.Empty, spanishOut = string.Empty, englishOut = string.Empty;
        if (!streamedAnyText)
        {
            frenchOut = await RunOnceAndGetTextAsync(frenchAgent, "Hello world! This is a workflow translation test.");
            spanishOut = await RunOnceAndGetTextAsync(spanishAgent, string.IsNullOrWhiteSpace(frenchOut) ? "Bonjour le monde !" : frenchOut);
            englishOut = await RunOnceAndGetTextAsync(englishAgent, string.IsNullOrWhiteSpace(spanishOut) ? "¡Hola mundo!" : spanishOut);
        }

        // 5) Print pretty results
        Console.WriteLine("\n=== Workflow Results ===\n");

        if (streamedAnyText)
        {
            PrintBlock("French", FindText(buffers, idToLabel, "French"));
            PrintBlock("Spanish", FindText(buffers, idToLabel, "Spanish"));
            PrintBlock("English", FindText(buffers, idToLabel, "English"));
        }
        else
        {
            PrintBlock("French", frenchOut);
            PrintBlock("Spanish", spanishOut);
            PrintBlock("English", englishOut);
        }

        Console.WriteLine("\n✅ Workflow complete!");
    }

    // ---- Helpers ----

    private static async Task<string> RunOnceAndGetTextAsync(AIAgent agent, string input)
    {
        // Use a thread to maintain context per agent invocation (optional here, but good practice)
        var thread = agent.GetNewThread();
        AgentRunResponse response = await agent.RunAsync(new ChatMessage(ChatRole.User, input), thread);

        // Extract all text content from response messages
        var text = string.Join(" ",
            response.Messages
                .SelectMany(m => m.Contents.OfType<TextContent>())
                .Select(t => t.Text)
                .Where(s => !string.IsNullOrWhiteSpace(s)));

        // Tidy whitespace
        return Cleanup(text);
    }

    private static string FindText(
        Dictionary<string, StringBuilder> buffers,
        Dictionary<string, string> idToLabel,
        string label)
    {
        var id = idToLabel.FirstOrDefault(kv => string.Equals(kv.Value, label, StringComparison.Ordinal)).Key;
        return id != null && buffers.TryGetValue(id, out var sb) ? Cleanup(sb.ToString()) : string.Empty;
    }

    private static void PrintBlock(string label, string text)
    {
        Console.WriteLine($"--- {label} ---");
        Console.WriteLine(string.IsNullOrWhiteSpace(text) ? "(no output)" : text);
        Console.WriteLine();
    }

    private static string Cleanup(string s) =>
        string.IsNullOrEmpty(s) ? s : s.Replace("  ", " ").Replace("  ", " ").Trim();
}
