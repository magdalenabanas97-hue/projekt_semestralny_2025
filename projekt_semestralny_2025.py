import sys
import re
import threading
import pandas as pd
import numpy as np
from Bio import Entrez, SeqIO
import itertools

# --- KLUCZOWE IMPORTY PYQT DLA WIELOWĄTKOWOŚCI I ZDARZEŃ ---
from PyQt6.QtWidgets import (QApplication, QWidget, QMainWindow, QVBoxLayout, QHBoxLayout,
                             QPushButton, QLabel, QLineEdit, QFileDialog, QTabWidget,
                             QListWidget, QListWidgetItem, QInputDialog, QMessageBox, QSizePolicy)
from PyQt6.QtCore import QObject, pyqtSignal, QThread, QEvent, QCoreApplication, QSize
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
import matplotlib.pyplot as plt
import seaborn as sns


# -----------------------------
# KLASY ZDARZEŃ DO KOMUNIKACJI Z WĄTKIEM GŁÓWNYM
# -----------------------------

class UpdateSeqEvent(QEvent):
    """Niestandardowe zdarzenie do aktualizacji sekwencji w GUI po pobraniu."""
    TYPE = QEvent.Type(QEvent.Type.User + 1)

    def __init__(self, seq_num, sequence):
        super().__init__(UpdateSeqEvent.TYPE)
        self.seq_num = seq_num
        self.sequence = sequence


class ErrorEvent(QEvent):
    """Niestandardowe zdarzenie do wyświetlania błędów z wątków pobocznych."""
    TYPE = QEvent.Type(QEvent.Type.User + 2)

    def __init__(self, title, message):
        super().__init__(ErrorEvent.TYPE)
        self.title = title
        self.message = message


# -----------------------------
# Ustawienia BioPython
# -----------------------------
Entrez.email = "magdalena.banas.97@gmail.com"


# -----------------------------
# Funkcje analityczne
# -----------------------------

def download_sequence_ncbi(acc_id):
    """Pobiera sekwencję z NCBI GenBank."""
    try:
        handle = Entrez.efetch(db="nucleotide", id=acc_id, rettype="fasta", retmode="text")
        record = SeqIO.read(handle, "fasta")
        handle.close()
        return str(record.seq).upper().replace("\n", "")
    except Exception as e:
        raise ConnectionError(f"Nie udało się pobrać sekwencji {acc_id}: {e}")


def load_sequence_file(path):
    """Wczytuje sekwencję z pliku FASTA/TXT."""
    sequence = ""
    try:
        with open(path, "r") as f:
            for line in f:
                if line.startswith(">"):
                    continue
                sequence += line.strip()
        return sequence.upper()
    except Exception as e:
        raise IOError(f"Nie udało się wczytać pliku {path}: {e}")


def find_motifs(sequence, motifs):
    """Zwraca DataFrame z pozycjami i liczba wystąpień motywów."""
    data = []
    for motif in motifs:
        # Używamy (?=...) do znajdowania zachodzących na siebie motywów
        positions = [m.start() for m in re.finditer(f"(?={motif})", sequence)]
        count = len(positions)
        data.append({"motif": motif, "count": count, "positions": positions})
    return pd.DataFrame(data)


def segment_sequence(sequence, segment_size):
    """Dzielenie sekwencji na segmenty o podanej długości."""
    return [sequence[i:i + segment_size] for i in range(0, len(sequence), segment_size)]


def motif_counts_per_segment(sequence, motifs, segment_size):
    segments = segment_sequence(sequence, segment_size)
    result = []
    for i, seg in enumerate(segments):
        # Formatowanie nazwy segmentu
        seg_start = i * segment_size + 1
        seg_end = min((i + 1) * segment_size, len(sequence))
        seg_dict = {"segment": f"{seg_start}-{seg_end}"}

        for motif in motifs:
            seg_dict[motif] = len(re.findall(f"(?={motif})", seg))
        result.append(seg_dict)
    return pd.DataFrame(result)


# -----------------------------
# Funkcje wizualizacji
# -----------------------------

def plot_bar(df_segments, seq_label="Sekwencja"):
    """Wykres słupkowy rozmieszczenia motywów w segmentach."""
    plt.style.use('dark_background')

    fig, ax = plt.subplots(figsize=(8, 5))
    df_plot = df_segments.melt(id_vars=["segment"], var_name="motif", value_name="count")
    sns.barplot(x="segment", y="count", hue="motif", data=df_plot, ax=ax, palette="viridis")
    ax.set_xlabel("Segment sekwencji")
    ax.set_ylabel("Liczba motywów")
    ax.set_title(f"Liczba motywów w segmentach ({seq_label})")

    if len(df_segments) > 20:
        plt.xticks(rotation=60, ha='right', fontsize=8)
    else:
        plt.xticks(rotation=0)

    plt.tight_layout()
    return fig


def plot_sequence_map(df_motifs, seq_length, seq_label="Sekwencja"):
    """Mapa sekwencji z rozmieszczeniem motywów - POPRAWIONA CZYTELNOŚĆ."""
    plt.style.use('dark_background')
    fig, ax = plt.subplots(figsize=(12, len(df_motifs) * 0.8 + 2))
    colors = plt.cm.tab10.colors

    legend_handles = {}

    for i, row in df_motifs.iterrows():
        motif = row["motif"]
        positions = row["positions"]
        color = colors[i % 10]

        if positions:
            # Tworzymy tablicę wartości Y dla danego motywu
            y_values = np.array([i + 1] * len(positions))
            # Dodajemy losowy szum w zakresie -0.2 do 0.2
            y_jitter = np.random.uniform(-0.2, 0.2, len(positions))
            y_values_with_jitter = y_values + y_jitter

            ax.plot(positions, y_values_with_jitter,
                    "o",
                    markersize=2,  # Zmniejszony rozmiar markera
                    color=color,
                    alpha=0.6,  # Dodana przezroczystość
                    label=motif)

            if motif not in legend_handles:
                legend_handles[motif] = plt.Line2D([0], [0], marker='o', color='w', label=motif,
                                                   markerfacecolor=color, markersize=8, linestyle='')

    ax.set_xlim(0, seq_length)
    ax.set_yticks(range(1, len(df_motifs) + 1))
    ax.set_yticklabels(df_motifs["motif"])
    ax.set_xlabel("Pozycja w sekwencji")
    ax.set_title(f"Rozmieszczenie motywów ({seq_label})")

    if legend_handles:
        ax.legend(handles=legend_handles.values(), loc='upper right', bbox_to_anchor=(1.15, 1.05))

    plt.tight_layout()
    return fig


def plot_pie_chart(df_motifs, seq_label="Sekwencja"):
    """Generuje wykres kołowy porównujący całkowitą liczbę wystąpień motywów."""
    plt.style.use('dark_background')

    data = df_motifs[df_motifs['count'] > 0]

    if data.empty:
        fig, ax = plt.subplots(figsize=(6, 6))
        ax.text(0.5, 0.5, "Brak wystąpień motywów.", ha='center', va='center', fontsize=14)
        ax.axis('off')
        ax.set_title(f"Udział motywów ({seq_label})")
        return fig

    counts = data['count']
    motifs = data['motif']

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.pie(counts,
           labels=motifs,
           autopct='%1.1f%%',
           startangle=90,
           colors=plt.cm.Set3.colors,
           wedgeprops={'edgecolor': 'black'})

    ax.axis('equal')
    ax.set_title(f"Udział motywów w sekwencji ({seq_label})")
    plt.tight_layout()
    return fig


def plot_comparison_heatmap(df_segments1, df_segments2, label1="Sekwencja 1", label2="Sekwencja 2"):
    """Generuje dwie sąsiadujące mapy cieplne porównujące gęstość motywów w obu sekwencjach."""
    plt.style.use('dark_background')

    motifs = [col for col in df_segments1.columns if col != 'segment']

    df1 = df_segments1.set_index('segment')[motifs].T
    df2 = df_segments2.set_index('segment')[motifs].T

    vmax = max(df1.values.max(), df2.values.max())
    vmin = min(df1.values.min(), df2.values.min())

    annot_val1 = True if df1.shape[1] < 30 else False
    annot_val2 = True if df2.shape[1] < 30 else False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, len(motifs) * 0.8 + 4), sharey=True)

    sns.heatmap(df1, annot=annot_val1, fmt="d", cmap="YlGnBu", ax=ax1,
                linewidths=.5, linecolor='gray',
                vmin=vmin, vmax=vmax,
                cbar=False)

    ax1.set_title(f"Heatmapa: {label1}")
    ax1.set_ylabel("Motyw")
    ax1.set_xlabel("Segment sekwencji")
    plt.sca(ax1)
    plt.xticks(rotation=90, fontsize=8)

    cbar_ax = fig.add_axes([0.92, 0.15, 0.02, 0.7])

    sns.heatmap(df2, annot=annot_val2, fmt="d", cmap="YlGnBu", ax=ax2,
                linewidths=.5, linecolor='gray',
                vmin=vmin, vmax=vmax,
                cbar=True, cbar_ax=cbar_ax, cbar_kws={'label': 'Liczba motywów'})

    ax2.set_title(f"Heatmapa: {label2}")
    ax2.set_ylabel("")
    ax2.set_xlabel("Segment sekwencji")
    plt.sca(ax2)
    plt.xticks(rotation=90, fontsize=8)

    plt.tight_layout(rect=[0, 0, 0.9, 1])
    return fig


# -----------------------------
# Klasa Worker dla obliczeń w tle
# -----------------------------
class AnalysisWorker(QObject):
    finished = pyqtSignal(list)
    error = pyqtSignal(str)

    def __init__(self, sequences_data, motifs, segment_size, parent=None):
        super().__init__(parent)
        self.sequences_data = sequences_data
        self.motifs = motifs
        self.segment_size = segment_size

    def run(self):
        try:
            results = []

            for sequence, seq_length, seq_label in self.sequences_data:
                df_motifs = find_motifs(sequence, self.motifs)
                df_segments = motif_counts_per_segment(sequence, self.motifs, self.segment_size)

                fig_bar = plot_bar(df_segments, seq_label)
                fig_map = plot_sequence_map(df_motifs, seq_length, seq_label)
                fig_pie = plot_pie_chart(df_motifs, seq_label)

                results.append((df_motifs, df_segments, fig_bar, fig_map, fig_pie, seq_label))

            self.finished.emit(results)
        except Exception as e:
            self.error.emit(str(e))


# -----------------------------
# Klasa GUI PyQt6
# -----------------------------

class DNAAnalyzerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Analiza Motywów DNA/RNA (Rozszerzona z Porównaniem)")
        self.setGeometry(100, 100, 1400, 800)

        self.setStyleSheet("""
            QMainWindow, QWidget, QListWidget {
                background-color: #1e1e1e;
                color: #ffffff;
            }
            QPushButton {
                background-color: #3a3a3a;
                border: 1px solid #555555;
                padding: 8px;
            }
            QPushButton:hover {
                background-color: #4c4c4c;
            }
            QLineEdit, QListWidget {
                background-color: #2c2c2c;
                border: 1px solid #555555;
                color: #ffffff;
            }
            QTabWidget::pane {
                border: 1px solid #555555;
            }
            QTabBar::tab {
                background: #3a3a3a;
                color: white;
                padding: 10px;
            }
            QTabBar::tab:selected {
                background: #1e1e1e;
                border-top: 2px solid #00aaff;
            }
        """)

        self.seq1 = ""
        self.seq2 = ""
        self.label_seq1 = "Sekwencja 1"
        self.label_seq2 = "Sekwencja 2"
        self.motifs = ["ATG", "TATA", "CGCG"]
        self.last_fig = None

        self.thread = None
        self.worker = None

        self.init_ui()

    def init_ui(self):
        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QHBoxLayout()
        main_widget.setLayout(main_layout)

        sidebar = QVBoxLayout()
        main_layout.addLayout(sidebar, 1)

        sidebar.addWidget(QLabel("Sekwencja 1"))
        self.entry_seq1 = QLineEdit()
        self.entry_seq1.setReadOnly(True)
        sidebar.addWidget(self.entry_seq1)
        btn_load_file1 = QPushButton("Wczytaj z pliku 🧬")
        btn_load_file1.clicked.connect(lambda: self.load_sequence(1))
        sidebar.addWidget(btn_load_file1)
        btn_download1 = QPushButton("Pobierz z NCBI 🌐")
        btn_download1.clicked.connect(lambda: self.download_sequence(1))
        sidebar.addWidget(btn_download1)

        sidebar.addWidget(QLabel("Sekwencja 2 (Porównanie)"))
        self.entry_seq2 = QLineEdit()
        self.entry_seq2.setReadOnly(True)
        sidebar.addWidget(self.entry_seq2)
        btn_load_file2 = QPushButton("Wczytaj z pliku 🧬")
        btn_load_file2.clicked.connect(lambda: self.load_sequence(2))
        sidebar.addWidget(btn_load_file2)
        btn_download2 = QPushButton("Pobierz z NCBI 🌐")
        btn_download2.clicked.connect(lambda: self.download_sequence(2))
        sidebar.addWidget(btn_download2)

        sidebar.addWidget(QLabel("Motywy do analizy"))
        self.list_motifs = QListWidget()
        self.list_motifs.setMinimumSize(QSize(0, 100))
        for m in self.motifs:
            self.list_motifs.addItem(QListWidgetItem(m))
        sidebar.addWidget(self.list_motifs)

        btn_add_motif = QPushButton("➕ Dodaj motyw")
        btn_add_motif.clicked.connect(self.add_motif)
        sidebar.addWidget(btn_add_motif)
        btn_remove_motif = QPushButton("➖ Usuń zaznaczony")
        btn_remove_motif.clicked.connect(self.remove_motif)
        sidebar.addWidget(btn_remove_motif)

        sidebar.addWidget(QLabel("Rozmiar segmentu (nt):"))
        self.entry_segment_size = QLineEdit("1000")
        sidebar.addWidget(self.entry_segment_size)

        btn_analyze = QPushButton("🚀 ROZPOCZNIJ ANALIZĘ")
        btn_analyze.clicked.connect(self.start_analysis)
        sidebar.addWidget(btn_analyze)

        btn_export_pdf = QPushButton("⬇️ Eksportuj do PDF")
        btn_export_pdf.clicked.connect(self.export_pdf)
        sidebar.addWidget(btn_export_pdf)

        self.label_status = QLabel("Status: oczekiwanie...")
        sidebar.addWidget(self.label_status)

        sidebar.addStretch(1)

        self.tabs = QTabWidget()
        main_layout.addWidget(self.tabs, 3)

        self.tab_bar = QWidget()
        self.tabs.addTab(self.tab_bar, "Wykresy słupkowe (Segmentacja)")
        self.bar_layout = QVBoxLayout()
        self.tab_bar.setLayout(self.bar_layout)

        self.tab_pie = QWidget()
        self.tabs.addTab(self.tab_pie, "Wykres kołowy (Udział motywów)")
        self.pie_layout = QVBoxLayout()
        self.tab_pie.setLayout(self.pie_layout)

        self.tab_map = QWidget()
        self.tabs.addTab(self.tab_map, "Mapa sekwencji (Rozmieszczenie)")
        self.map_layout = QVBoxLayout()
        self.tab_map.setLayout(self.map_layout)

        self.tab_heat = QWidget()
        self.tabs.addTab(self.tab_heat, "Heatmap (Porównanie)")
        self.heat_layout = QVBoxLayout()
        self.tab_heat.setLayout(self.heat_layout)

    def load_sequence(self, seq_num):
        path, _ = QFileDialog.getOpenFileName(self, "Wybierz plik FASTA/TXT", "", "FASTA/TXT (*.fasta *.fa *.txt)")
        if path:
            try:
                seq = load_sequence_file(path)
                filename = path.split('/')[-1]
                if seq_num == 1:
                    self.seq1 = seq
                    self.label_seq1 = filename
                    self.entry_seq1.setText(f"Plik: {filename} | Długość: {len(seq)} nt")
                else:
                    self.seq2 = seq
                    self.label_seq2 = filename
                    self.entry_seq2.setText(f"Plik: {filename} | Długość: {len(seq)} nt")
            except IOError as e:
                QMessageBox.critical(self, "Błąd wczytywania", str(e))

    def download_sequence(self, seq_num):
        acc_id, ok = QInputDialog.getText(self, "NCBI Accession ID", "Wpisz Accession ID (np. NM_000522):")
        if ok and acc_id:
            self.label_status.setText(f"Pobieranie {acc_id} ...")

            seq_label = f"NCBI ({acc_id})"

            def thread_func():
                try:
                    seq = download_sequence_ncbi(acc_id)
                    QCoreApplication.postEvent(self, UpdateSeqEvent(seq_num, seq))

                    if seq_num == 1:
                        self.label_seq1 = seq_label
                    else:
                        self.label_seq2 = seq_label
                except Exception as e:
                    QCoreApplication.postEvent(self, ErrorEvent("Błąd pobierania", str(e)))

            threading.Thread(target=thread_func).start()

    def add_motif(self):
        motif, ok = QInputDialog.getText(self, "Dodaj motyw", "Wpisz motyw DNA/RNA (np. GATA):")
        if ok and motif:
            validated_motif = re.sub(r'[^ATCGUatcgu]', '', motif.upper())
            if validated_motif:
                self.list_motifs.addItem(QListWidgetItem(validated_motif))
            else:
                QMessageBox.warning(self, "Niepoprawny motyw", "Motyw może zawierać tylko litery A, T, C, G, U.")

    def remove_motif(self):
        for item in self.list_motifs.selectedItems():
            self.list_motifs.takeItem(self.list_motifs.row(item))

    def start_analysis(self):
        sequences_to_analyze = []

        if self.seq1:
            sequences_to_analyze.append((self.seq1, len(self.seq1), self.label_seq1))

        if self.seq2:
            sequences_to_analyze.append((self.seq2, len(self.seq2), self.label_seq2))

        if not sequences_to_analyze:
            QMessageBox.warning(self, "Brak danych", "Wczytaj przynajmniej Sekwencję 1.")
            return

        motifs = [self.list_motifs.item(i).text() for i in range(self.list_motifs.count())]
        if not motifs:
            QMessageBox.warning(self, "Brak motywów", "Dodaj przynajmniej jeden motyw.")
            return

        try:
            segment_size = int(self.entry_segment_size.text())
            if segment_size < 10:
                raise ValueError("Rozmiar segmentu musi być większy niż 10.")
        except ValueError as e:
            QMessageBox.critical(self, "Błąd wejścia",
                                 f"Niepoprawny rozmiar segmentu. Wpisz liczbę całkowitą większą niż 10.")
            return

        self.label_status.setText("Analiza w toku ...")

        self.thread = QThread()
        self.worker = AnalysisWorker(sequences_to_analyze, motifs, segment_size)
        self.worker.moveToThread(self.thread)

        self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.analysis_finished)
        self.worker.error.connect(self.analysis_error)

        self.worker.finished.connect(self.thread.quit)
        self.worker.error.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater)
        self.worker.error.connect(self.worker.deleteLater)
        self.thread.finished.connect(self.thread.deleteLater)

        self.thread.start()

    def analysis_error(self, message):
        QMessageBox.critical(self, "Błąd analizy", f"Wystąpił błąd podczas analizy: {message}")
        self.label_status.setText("Błąd analizy")

    def analysis_finished(self, results):
        self.clear_layout(self.bar_layout)
        self.clear_layout(self.map_layout)
        self.clear_layout(self.pie_layout)
        self.clear_layout(self.heat_layout)

        num_seq = len(results)

        hbox_bar = QHBoxLayout()
        hbox_map = QHBoxLayout()
        hbox_pie = QHBoxLayout()

        df_segments_list = []
        labels_list = []

        for i, (df_motifs, df_segments, fig_bar, fig_map, fig_pie, seq_label) in enumerate(results):
            file_name = f"motif_segments_{seq_label.replace(' ', '_')}_seq{i + 1}.csv"
            df_segments.to_csv(file_name, index=False)

            df_segments_list.append(df_segments)
            labels_list.append(seq_label)

            canvas_bar = FigureCanvas(fig_bar)
            canvas_bar.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            hbox_bar.addWidget(canvas_bar)

            canvas_pie = FigureCanvas(fig_pie)
            canvas_pie.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            hbox_pie.addWidget(canvas_pie)

            canvas_map = FigureCanvas(fig_map)
            canvas_map.setSizePolicy(
                QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
            )
            hbox_map.addWidget(canvas_map)

        self.bar_layout.addLayout(hbox_bar)
        self.pie_layout.addLayout(hbox_pie)
        self.map_layout.addLayout(hbox_map)

        if num_seq == 2:
            try:
                fig_heat = plot_comparison_heatmap(df_segments_list[0], df_segments_list[1],
                                                   labels_list[0], labels_list[1])
                canvas_heat = FigureCanvas(fig_heat)
                canvas_heat.setSizePolicy(
                    QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
                )
                self.heat_layout.addWidget(canvas_heat)

            except Exception as e:
                error_message = f"Błąd generowania Heatmapy: {e}"
                self.heat_layout.addWidget(QLabel(error_message))
                print(error_message)

        self.last_fig = results[0][2]

        if num_seq > 1:
            self.label_status.setText(f"Analiza porównawcza zakończona. Wyniki zapisane w CSV.")
        else:
            self.label_status.setText("Analiza zakończona. Wyniki zapisane w motif_segments.csv")

        self.tabs.setCurrentIndex(0)

    def clear_layout(self, layout):
        from PyQt6.QtWidgets import QSizePolicy

        for i in reversed(range(layout.count())):
            item = layout.itemAt(i)
            if item.widget():
                item.widget().setParent(None)
            elif item.layout():
                self.clear_layout(item.layout())
                item.layout().setParent(None)

    def export_pdf(self):
        if self.last_fig is None:
            QMessageBox.warning(self, "Brak danych", "Najpierw przeprowadź analizę, aby wygenerować wykres.")
            return

        file_path, _ = QFileDialog.getSaveFileName(self, "Zapisz wykres jako PDF", "wyniki_analizy.pdf",
                                                   "PDF Files (*.pdf)")

        if file_path:
            try:
                self.last_fig.savefig(file_path, format='pdf', bbox_inches='tight')
                QMessageBox.information(self, "Sukces", f"Wykres zapisano do: {file_path}")
            except Exception as e:
                QMessageBox.critical(self, "Błąd eksportu", f"Nie udało się zapisać pliku: {e}")

    def customEvent(self, event):
        if isinstance(event, UpdateSeqEvent):
            seq = event.sequence
            seq_num = event.seq_num
            length_info = f"Pobrane: {len(seq)} nt"

            if seq_num == 1:
                self.seq1 = seq
                self.entry_seq1.setText(length_info)
                self.label_seq1 = "Sekwencja 1 (NCBI)"
            else:
                self.seq2 = seq
                self.entry_seq2.setText(length_info)
                self.label_seq2 = "Sekwencja 2 (NCBI)"

            self.label_status.setText(f"Pobieranie zakończone: {len(seq)} nt")

        elif isinstance(event, ErrorEvent):
            QMessageBox.critical(self, event.title, event.message)
            self.label_status.setText("Błąd")


if __name__ == "__main__":
    from PyQt6.QtWidgets import QSizePolicy

    try:
        app = QApplication(sys.argv)
    except RuntimeError:
        app = QCoreApplication.instance()

    window = DNAAnalyzerApp()
    window.show()

    sys.exit(app.exec())

#KONIEC
