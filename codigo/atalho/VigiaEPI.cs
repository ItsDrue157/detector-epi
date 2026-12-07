// Abre o detector de EPI com dois cliques. O VigiaEPI.exe fica na raiz do projeto;
// para a área de trabalho, crie um atalho para ele (botão direito > Enviar para > Área de trabalho).
//
// Na primeira vez (sem a pasta venv), cria o ambiente Python e instala as dependências.
// Argumentos passados ao .exe vão para o detectar_epi.py (ex.: VigiaEPI.exe --gpu).
//
// Para recompilar:  codigo\atalho\compilar.bat

using System;
using System.Diagnostics;
using System.IO;
using System.Windows.Forms;

[assembly: System.Reflection.AssemblyTitle("VigiaEPI")]
[assembly: System.Reflection.AssemblyProduct("VigiaEPI - Detector de EPI")]

class VigiaEPI
{
    const string Titulo = "VigiaEPI";

    [STAThread]
    static int Main(string[] args)
    {
        string raiz = AppDomain.CurrentDomain.BaseDirectory.TrimEnd('\\');

        if (!File.Exists(Path.Combine(raiz, @"codigo\detectar_epi.py")))
        {
            MessageBox.Show("Não achei codigo\\detectar_epi.py.\n\nO VigiaEPI.exe precisa ficar na pasta " +
                            "principal do projeto (a que tem as pastas codigo, modelos e dados).\n" +
                            "Para usar na área de trabalho, crie um ATALHO em vez de mover o arquivo.",
                            Titulo, MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }

        string extras = "";
        foreach (string a in args)
            extras += " \"" + a.Replace("\"", "") + "\"";
        string rodar = "\"venv\\Scripts\\python.exe\" codigo\\detectar_epi.py" + extras;

        string comando;
        if (File.Exists(Path.Combine(raiz, @"venv\Scripts\python.exe")))
        {
            comando = rodar;
        }
        else
        {
            DialogResult r = MessageBox.Show(
                "Primeira vez neste computador: vou preparar o ambiente.\n\n" +
                "Precisa de internet e do Python instalado (python.org, marque \"Add Python to PATH\").\n" +
                "Leva alguns minutos. Continuar?",
                Titulo, MessageBoxButtons.YesNo, MessageBoxIcon.Information);
            if (r != DialogResult.Yes)
                return 0;
            // "py" é o lançador do Python no Windows; se não existir, tenta "python".
            comando = "echo Preparando o ambiente (so na primeira vez)... && " +
                      "(py -m venv venv || python -m venv venv) && " +
                      "\"venv\\Scripts\\python.exe\" -m pip install -r requirements.txt && " + rodar;
        }

        // Se der erro, a janela fica aberta para a pessoa ler a mensagem.
        string interno = "title " + Titulo + " & cd /d \"" + raiz + "\" & (" + comando + ") || " +
                         "(echo. & echo ===== Deu erro. Leia a mensagem acima. ===== & pause)";
        ProcessStartInfo info = new ProcessStartInfo("cmd.exe", "/s /c \"" + interno + "\"");
        info.WorkingDirectory = raiz;
        info.UseShellExecute = false;
        try
        {
            Process.Start(info);
        }
        catch (Exception e)
        {
            MessageBox.Show("Não consegui abrir o detector:\n" + e.Message, Titulo,
                            MessageBoxButtons.OK, MessageBoxIcon.Error);
            return 1;
        }
        return 0;
    }
}
