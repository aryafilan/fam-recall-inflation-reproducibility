# Data Penelitian FAM

## Sumber dan Provenance

- Atribusi: Quran Tajweed project (cpfair), "quran-tajweed"; https://github.com/cpfair/quran-tajweed
- Berkas: output/tajweed.hafs.uthmani-pause-sajdah.json
- Commit sumber: 496f71cd191da00fa2a37ded79dbbddb033bb0ad
- Git blob SHA-1: ee487e24694ac986f5ad7b0f9855350aae6328bb
- Lisensi artefak anotasi: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), sebagaimana dinyatakan dalam README sumber.
- Diperiksa melalui GitHub pada 2026-12-25. Berkas JSON sumber lengkap berhasil dibaca (5.578.730 karakter).
- Data yang disimpan: tajweed-counts.csv, agregasi jumlah anotasi setiap jenis per surah; tanpa teks Al-Qur'an dan tanpa mengubah anotasi sumber.

## Kamus Data

- surah: nomor surah 1--114.
- ayah_count: banyaknya catatan ayat dalam surah.
- 18 kolom lainnya: jumlah catatan anotasi dengan nama kategori persis sebagaimana muncul pada JSON asal.
- Total: 114 baris surah, 6.236 ayat, 60.057 anotasi.

CSV diturunkan dengan mengagregasi setiap daftar annotations berdasarkan surah dan nama rule. Status: sudah dibaca dari sumber dan dihitung; anotasi belum divalidasi independen oleh ahli tajwid. Frekuensi ini tidak mengukur kesulitan bacaan atau kualitas bacaan seseorang.

## Mengulang Ekstraksi

Dari root repositori:

```bash
python kode/extract_counts.py --out data/tajweed-counts.csv
```

Apabila akses jaringan diblokir, unduh berkas JSON dari URL raw commit yang sama lalu jalankan dengan --raw PATH. Skrip memeriksa Git blob SHA-1 sebelum parsing. Pengolahan yang menghasilkan CSV saat ini memakai pembacaan GitHub dan agregasi langsung; pengunduhan ulang via Python belum dijalankan di lingkungan lokal karena akses HTTPS terblokir. CSV kanonik memakai newline LF.
