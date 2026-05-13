import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

def load_data(file_path):
    print(f"Chargement des données depuis {file_path}...")
    full_path = os.path.join(SCRIPT_DIR, file_path) if not os.path.isabs(file_path) else file_path
    if not os.path.exists(full_path):
        raise FileNotFoundError(f"Le fichier de données est introuvable : {full_path}")
    df = pd.read_csv(full_path)
    return df

def clean_data(df):
    print("Nettoyage des données...")
    cols_to_keep = ['season', 'round', 'driver_id', 'driver_name', 'constructor_id', 'constructor', 'grid', 'position', 'points']
    df = df[[c for c in cols_to_keep if c in df.columns]].copy()
    df['position'] = pd.to_numeric(df['position'], errors='coerce')
    df['position'] = df['position'].fillna(99)
    df['grid'] = pd.to_numeric(df['grid'], errors='coerce').fillna(0)
    df['points'] = pd.to_numeric(df['points'], errors='coerce').fillna(0)
    df['est_gagnant'] = (df['position'] == 1).astype(int)
    
    return df

def perform_eda(df):
    print("Réalisation de l'analyse exploratoire (EDA) et génération des graphiques...")
    
    wins = df[df['est_gagnant'] == 1]['driver_name'].value_counts().head(10)
    plt.figure(figsize=(10, 6))
    wins.plot(kind='bar', color='gold', edgecolor='black')
    plt.title('Top 10 des Pilotes par Nombre de Victoires', fontsize=14, fontweight='bold')
    plt.xlabel('Pilote', fontsize=12)
    plt.ylabel('Nombre de Victoires', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, 'victoires_pilotes.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    plt.figure(figsize=(8, 5))
    plt.hist(df[df['points'] > 0]['points'], bins=20, color='skyblue', edgecolor='black')
    plt.title('Distribution des Points (Supérieurs à 0)', fontsize=14, fontweight='bold')
    plt.xlabel('Points', fontsize=12)
    plt.ylabel('Fréquence', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, 'distribution_points.png'), dpi=150, bbox_inches='tight')
    plt.close()
    
    plt.figure(figsize=(8, 8))
    sample_df = df[(df['grid'] > 0) & (df['position'] <= 20)].sample(min(5000, len(df)), random_state=42)
    plt.scatter(sample_df['grid'], sample_df['position'], alpha=0.1, color='red')
    plt.title('Position sur la Grille vs Position à l\'Arrivée', fontsize=14, fontweight='bold')
    plt.xlabel('Position sur la Grille', fontsize=12)
    plt.ylabel('Position à l\'Arrivée', fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(SCRIPT_DIR, 'grille_vs_arrivee.png'), dpi=150, bbox_inches='tight')
    plt.close()
    

def engineer_features(df):
    print("Création de nouvelles caractéristiques (Feature Engineering)...")
    
    driver_freq = df['driver_id'].value_counts().to_dict()
    constructor_freq = df['constructor_id'].value_counts().to_dict()
    
    df['freq_pilote'] = df['driver_id'].map(driver_freq)
    df['freq_constructeur'] = df['constructor_id'].map(constructor_freq)
    
    df = df.sort_values(['season', 'round'])
    df['victoires_cumulees'] = df.groupby('driver_id')['est_gagnant'].cumsum() - df['est_gagnant']
    df['points_cumules'] = df.groupby('driver_id')['points'].cumsum() - df['points']
    
    features = ['season', 'round', 'grid', 'freq_pilote', 'freq_constructeur', 'victoires_cumulees', 'points_cumules']
    
    df[features] = df[features].fillna(0)
    
    # Normalisation
    for f in features:
        mean = df[f].mean()
        std = df[f].std()
        if std > 0:
            df[f] = (df[f] - mean) / std
            
    X = df[features].values
    y = df['est_gagnant'].values
    
    return df, X, y, features

class F1Predictor(nn.Module):
    def __init__(self, input_dim):
        super(F1Predictor, self).__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        
    def forward(self, x):
        return self.net(x)

def train_model(X, y):
    print("Entraînement du modèle PyTorch...")
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X[:split_idx], X[split_idx:]
    y_train, y_test = y[:split_idx], y[split_idx:]
    
    X_train_t = torch.tensor(X_train, dtype=torch.float32)
    y_train_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
    X_test_t = torch.tensor(X_test, dtype=torch.float32)
    y_test_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)
    
    dataset = TensorDataset(X_train_t, y_train_t)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    model = F1Predictor(input_dim=X_train.shape[1])
    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    epochs = 30 # Nombre d'époques pour l'entraînement
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for batch_X, batch_y in dataloader:
            optimizer.zero_grad()
            outputs = model(batch_X)
            loss = criterion(outputs, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            
        avg_train_loss = total_loss / len(dataloader)
        train_losses.append(avg_train_loss)
        
        # Calculer la perte de validation à chaque époque
        model.eval()
        with torch.no_grad():
            val_preds = model(X_test_t)
            val_loss = criterion(val_preds, y_test_t).item()
        val_losses.append(val_loss)
        
        print(f"Époque {epoch+1}/{epochs}, Perte Entraînement : {avg_train_loss:.4f}, Perte Validation : {val_loss:.4f}")
        

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(range(1, epochs + 1), train_losses, marker='o', color='#E74C3C', linewidth=2, markersize=5, label='Perte d\'Entraînement')
    ax.plot(range(1, epochs + 1), val_losses, marker='s', color='#3498DB', linewidth=2, markersize=5, label='Perte de Validation')
    ax.set_title('Évolution de la Perte (Loss) pendant l\'Entraînement', fontsize=14, fontweight='bold')
    ax.set_xlabel('Époques', fontsize=12)
    ax.set_ylabel('Perte (Loss / BCE)', fontsize=12)
    ax.legend(fontsize=11, loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_facecolor('#FAFAFA')
    fig.tight_layout()
    fig.savefig(os.path.join(SCRIPT_DIR, 'courbe_perte.png'), dpi=150, bbox_inches='tight')
    plt.close(fig)
        
    model.eval()
    with torch.no_grad():
        test_preds = model(X_test_t)
        test_loss = criterion(test_preds, y_test_t).item()
        preds_class = (test_preds > 0.5).float()
        accuracy = (preds_class == y_test_t).float().mean().item()
        
    print(f"Perte Test Finale : {test_loss:.4f}, Précision Test : {accuracy:.4f}")
    
    test_preds_np = test_preds.numpy().flatten()
    y_test_np = y_test_t.numpy().flatten()
    
    sorted_indices = np.argsort(test_preds_np)
    sorted_preds = test_preds_np[sorted_indices]
    sorted_actual = y_test_np[sorted_indices]
    
    fig2, ax2 = plt.subplots(figsize=(12, 7))
    
    ax2.scatter(range(len(sorted_actual)), sorted_actual, color='#E67E22', alpha=0.15, 
                label='Valeur Réelle (0=Perdant, 1=Gagnant)', s=8, zorder=2)
    
    ax2.plot(sorted_preds, color='#2980B9', linewidth=2.5, label='Probabilité Prédite', zorder=3)
    
    ax2.axhline(y=0.5, color='#E74C3C', linestyle='--', linewidth=1.5, alpha=0.7, label='Seuil de Décision (0.5)')
    
    x_range = np.arange(len(sorted_preds))
    z = np.polyfit(x_range, sorted_preds, 5)
    p = np.poly1d(z)
    ax2.plot(x_range, p(x_range), color='#27AE60', linewidth=2, linestyle='-.', 
             label='Régression Polynomiale (degré 5)', zorder=4)
    
    ax2.set_title('Régression des Prédictions sur l\'Ensemble de Test', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Échantillons (Triés par probabilité prédite)', fontsize=12)
    ax2.set_ylabel('Probabilité de Victoire', fontsize=12)
    ax2.legend(fontsize=10, loc='upper left')
    ax2.grid(True, alpha=0.3)
    ax2.set_facecolor('#FAFAFA')
    ax2.set_ylim(-0.05, 1.05)
    fig2.tight_layout()
    fig2.savefig(os.path.join(SCRIPT_DIR, 'regression_predictions.png'), dpi=150, bbox_inches='tight')
    plt.close(fig2)
    
    return model, test_preds_np

def save_to_excel(df_clean, df_feat, summary_stats, output_file):
    output_path = os.path.join(SCRIPT_DIR, output_file)
    try:
        summary_renamed = summary_stats.copy()
        stat_rename = {
            'count': 'Nombre',
            'unique': 'Unique',
            'top': 'Plus fréquent',
            'freq': 'Fréquence',
            'mean': 'Moyenne',
            'std': 'Écart-type',
            'min': 'Minimum',
            '25%': '1er Quartile (25%)',
            '50%': 'Médiane (50%)',
            '75%': '3ème Quartile (75%)',
            'max': 'Maximum'
        }
        summary_renamed.index = [stat_rename.get(str(idx), str(idx)) for idx in summary_renamed.index]
        
        with pd.ExcelWriter(output_path, engine='openpyxl') as writer:
            summary_renamed.to_excel(writer, sheet_name='Statistiques Résumées')
            df_clean.head(1000).to_excel(writer, sheet_name='Données Nettoyées', index=False)
            df_feat.head(1000).to_excel(writer, sheet_name='Caractéristiques', index=False)
        
        import openpyxl
        from openpyxl.drawing.image import Image as xlImage
        
        wb = openpyxl.load_workbook(output_path)
        ws = wb.create_sheet('Graphiques')
        
        from openpyxl.styles import Font, Alignment
        title_font = Font(name='Arial', size=14, bold=True, color='1F4E79')
        
        images_to_insert = [
            ('victoires_pilotes.png', 'A1', 'B2', 'Top 10 des Pilotes par Nombre de Victoires'),
            ('distribution_points.png', 'A35', 'B36', 'Distribution des Points'),
            ('grille_vs_arrivee.png', 'A70', 'B71', 'Position Grille vs Position Arrivée'),
            ('courbe_perte.png', 'A105', 'B106', 'Courbe de la Perte (Loss) pendant l\'Entraînement'),
            ('regression_predictions.png', 'A140', 'B141', 'Régression des Prédictions sur l\'Ensemble de Test'),
        ]
        
        for img_file, title_cell, img_cell, title_text in images_to_insert:
            img_path = os.path.join(SCRIPT_DIR, img_file)
            #  le titre
            ws[title_cell] = title_text
            ws[title_cell].font = title_font
            ws[title_cell].alignment = Alignment(horizontal='left')
            
            if os.path.exists(img_path):
                img = xlImage(img_path)
                img.width = 700
                img.height = 420
                ws.add_image(img, img_cell)
            else:
                print(f"  [MANQUANT] Image introuvable : {img_path}")
                
        wb.save(output_path)
    except Exception as e:
        print(f"Échec de l'écriture du fichier Excel ou de l'insertion des images : {e}")
        import traceback
        traceback.print_exc()

def main():
    try:
        data_file = 'f1_results.csv'
        output_excel = 'f1_analyse_resultats.xlsx'
        
        df = load_data(data_file)
        if df.empty:
            raise ValueError("Le jeu de données est vide.")
            
        df_clean = clean_data(df)
        
        summary_stats = df_clean.describe(include='all')
        print("\n--- Statistiques Résumées ---")
        print(summary_stats)
        perform_eda(df_clean)
        
        df_feat, X, y, feature_names = engineer_features(df_clean)
        
        model, test_predictions = train_model(X, y)
        
        latest_season_raw = df_clean['season'].max()
        latest_round_raw = df_clean[df_clean['season'] == latest_season_raw]['round'].max()
        
        latest_race_clean = df_clean[(df_clean['season'] == latest_season_raw) & (df_clean['round'] == latest_round_raw)]
        latest_race = df_feat.loc[latest_race_clean.index].copy()
        
        if not latest_race.empty:
            X_latest = latest_race[feature_names].values
            X_latest_t = torch.tensor(X_latest, dtype=torch.float32)
            model.eval()
            with torch.no_grad():
                preds = model(X_latest_t).numpy().flatten()
            
            latest_race['probabilite_victoire'] = preds
            latest_race['driver_name'] = latest_race_clean['driver_name'].values
            predicted_winner = latest_race.sort_values('probabilite_victoire', ascending=False).iloc[0]
            
            print(f"\n--- Prédiction pour la Saison {latest_season_raw} Manche {latest_round_raw} ---")
            print(f"Gagnant Prédit : {predicted_winner['driver_name']} (Probabilité : {predicted_winner['probabilite_victoire']:.4f})")
            actual_winners = latest_race_clean[latest_race_clean['position']==1]['driver_name'].values
            print(f"Gagnant Réel : {actual_winners[0] if len(actual_winners)>0 else 'Inconnu'}")
        
        save_to_excel(df_clean, df_feat, summary_stats, output_excel)
        
    except Exception as e:
        print(f"[ERREUR] Une erreur s'est produite : {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
