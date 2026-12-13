from pyspark.sql import SparkSession
from pyspark.sql.types import *
from pyspark.sql.types import NumericType
from pyspark.sql.functions import *
import json

spark = SparkSession.builder \
    .appName("Spotify Analiza podataka") \
    .config("spark.sql.adaptive.enabled", "true") \
    .config("spark.sql.adaptive.coalescePartitions.enabled", "true") \
    .getOrCreate()

spotify_schema = StructType([
    StructField("index", IntegerType(), True),  
    StructField("track_id", StringType(), True),
    StructField("artists", StringType(), True),
    StructField("album_name", StringType(), True),
    StructField("track_name", StringType(), True),
    StructField("popularity", IntegerType(), True),  
    StructField("duration_ms", LongType(), True),
    StructField("explicit", BooleanType(), True),   
    StructField("danceability", DoubleType(), True),  
    StructField("energy", DoubleType(), True),
    StructField("key", IntegerType(), True),       
    StructField("loudness", DoubleType(), True),
    StructField("mode", IntegerType(), True),       
    StructField("speechiness", DoubleType(), True),
    StructField("acousticness", DoubleType(), True),
    StructField("instrumentalness", DoubleType(), True),
    StructField("liveness", DoubleType(), True),
    StructField("valence", DoubleType(), True),
    StructField("tempo", DoubleType(), True),
    StructField("time_signature", IntegerType(), True),  
    StructField("track_genre", StringType(), True)
])

print("Ucitavanje podataka..")
df = spark.read \
    .option("header", "true") \
    .option("inferSchema", "false") \
    .schema(spotify_schema) \
    .csv("data/dataset.csv")
    
print("Broj redova:", df.count())
print("Broj kolona:", len(df.columns))
print("\nŠema podataka:")
df.printSchema()

# Prikaz prvih pet redova 
print("\nPrvih 5 redova:")
# df.show(5)

df = df.drop("index")

print("\nANALIZA DISTRIBUCIJE PODATAKA")
def write_compact_distributions(df, out_path="spotify_distribution_analysis.json", rel_err=0.01):
    total_rows = df.count()

    
    non_null_row = df.agg(*[
        count(when(col(c).isNotNull(), 1)).alias(c) for c in df.columns
    ]).collect()[0].asDict()

    distinct_row = df.agg(*[
        count_distinct(c).alias(c) for c in df.columns
    ]).collect()[0].asDict()

    print("\nKlasifikujemo kolone prema tipu")
    boolean_cols, numeric_cols, string_cols = [], [], []
    for f in df.schema.fields:
        if isinstance(f.dataType, BooleanType):
            boolean_cols.append(f.name)
        elif isinstance(f.dataType, NumericType):
            numeric_cols.append(f.name)
        else:
            string_cols.append(f.name)

    result = {"total_rows": int(total_rows), "columns": {}}

    for c in df.columns:
        result["columns"][c] = {
            "type": ("boolean" if c in boolean_cols else
                     "numeric" if c in numeric_cols else
                     "string"),
            "non_null": int(non_null_row.get(c, 0)),
            "distinct": int(distinct_row.get(c, 0))
        }

    # boolean kolone
    print("\nEksplotacija boolean kolona!")
    for c in boolean_cols:
        vc = df.groupBy(c).agg(count("*").alias("n")).collect()
        true_n = next((int(r["n"]) for r in vc if r[c] is True), 0)
        false_n = next((int(r["n"]) for r in vc if r[c] is False), 0)
        result["columns"][c].update({"true": true_n, "false": false_n})

    # numeric kolone
    print("\nEksplotacija numerickih kolona!")
    for c in numeric_cols:
        stats = (df.agg(
            min(c).alias("min"),
            max(c).alias("max"),
            avg(c).alias("mean"),
            stddev(c).alias("stddev")
        ).collect()[0])

        median = None
        if result["columns"][c]["non_null"] > 0:
            median = df.approxQuantile(c, [0.5], rel_err)[0]

        result["columns"][c].update({
            "min": None if stats["min"] is None else float(stats["min"]),
            "max": None if stats["max"] is None else float(stats["max"]),
            "mean": None if stats["mean"] is None else float(stats["mean"]),
            "stddev": None if stats["stddev"] is None else float(stats["stddev"]),
            "median": median
        })

    with open("spotify_distribution_analysis.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)


write_compact_distributions(df, "spotify_distribution_analysis.json")
print("\nAnaliza distribucije završena i sačuvana u 'spotify_distribution_analysis.json'")

print("\nANALIZA SPOTIFY SKUPA PODATAKA")

#[1] PRIKAZ 10 NAJPOPULARNIJIH KOLABORACIJA I UTICAJA KOLABORACIJA NA MANJE POPULARNOG IZVODJACA
print("\n10 najpopularnijih kolaboracija")

collab_songs = (
    df.filter(col("artists").contains(";"))
      .withColumn("artist_array", split(col("artists"), r"\s*;\s*"))
      .withColumn("artist_array", expr("transform(artist_array, x -> trim(lower(x)))"))
      .withColumn("collab_key", concat_ws(" ; ", array_sort(col("artist_array"))))
)

top10_collab_songs = (
    collab_songs.groupBy("collab_key")
        .agg(
            count("*").alias("num_songs"),
            avg("popularity").alias("avg_popularity")
        )
        .orderBy(col("num_songs").desc(), col("avg_popularity").desc())
        .limit(10)
)

top10_collab_songs.show(truncate=False)

print("\nPrikaz kakav uticaj kolaboracija ima na solo izvodjace:")
solo_songs_df = (
    df.filter(~col("artists").contains(";"))
      .withColumn("artist_norm", trim(lower(col("artists"))))
)
avg_solo_popularity = solo_songs_df.groupBy("artist_norm") \
    .agg(avg("popularity").alias("solo_avg_pop"))

exploded_collabs = (
    collab_songs
      .select("collab_key", explode(col("artist_array")).alias("individual_artist"))
      .join(top10_collab_songs.select("collab_key"), "collab_key", "inner")
)

joined_df = exploded_collabs.join(
    avg_solo_popularity,
    exploded_collabs["individual_artist"] == avg_solo_popularity["artist_norm"],
    "left"
).fillna({"solo_avg_pop": 0.0})

less_pop_per_collab = joined_df.groupBy("collab_key") \
    .agg(min("solo_avg_pop").alias("less_pop_solo_avg"))

final_comparison = (
    top10_collab_songs.join(less_pop_per_collab, "collab_key", "left")
        .withColumn("popularity_difference",
                    col("avg_popularity") - col("less_pop_solo_avg"))
        .orderBy(col("num_songs").desc(), col("avg_popularity").desc())
)

final_comparison.show(truncate=False)

#[2] BREAKTHROUGH PJESME
print("\nPrikaz breakthrough pjesama")
avg_album_popularity = df.groupBy("album_name").agg(
    avg("popularity").alias("avg_album_pop")
)

df_with_avg_album_popularity = df.join(avg_album_popularity, "album_name")

breakthrough_songs = df_with_avg_album_popularity \
    .filter(col("avg_album_pop") < 50) \
    .filter(col("popularity") > 80)

print("\nUkupan broj breakthrough pjesama: " + str(breakthrough_songs.count()))
print("\nPrimjer 5 breakthrough pjesama: ")
breakthrough_songs.select("track_name", "artists", "popularity").show(5, truncate=False)

print("\nAnaliza audio karakteristika breakthrough pjesama:")
breakthrough_audio_avg = breakthrough_songs.agg(
    avg("energy").alias("avg_energy"),
    avg("danceability").alias("avg_danceability"),
    avg("valence").alias("avg_valence")
)
    
album_songs_avg = df_with_avg_album_popularity \
    .filter(col("avg_album_pop") < 50) \
    .agg(
        avg("energy").alias("album_avg_energy"),
        avg("danceability").alias("album_avg_danceability"),
        avg("valence").alias("album_avg_valence")
    )

print("\nOdnos audio karakteristika u odnosu na prosjecne karakteristike ostalih pjesama u albumu")
breakthrough_audio_avg.join(album_songs_avg).show()

#[3] ANALIZA OPTIMALNIH RASPONA TEMPA
print("\nAnaliza optimalnih raspona tempa")
top_5_genres_rows = (
    df.filter(col("track_genre").isNotNull())
      .groupBy("track_genre")
      .agg(count("*").alias("n"))
      .orderBy(col("n").desc(), col("track_genre").asc()) 
      .limit(5)
      .select("track_genre")
      .collect()
)
top_5_genres = [r["track_genre"] for r in top_5_genres_rows]

print(f"Top 5 zanrova su: {top_5_genres}")

df_with_tempo_bins = (
    df.withColumn(
        "tempo_bin",
        when(col("tempo") < 100, lit("<100 BPM"))
        .when((col("tempo") >= 100) & (col("tempo") <= 120), lit("100-120 BPM"))
        .otherwise(lit(">120 BPM"))
    )
)

order_expr = (
    when(col("tempo_bin") == "<100 BPM", lit(1))
    .when(col("tempo_bin") == "100-120 BPM", lit(2))
    .otherwise(lit(3))
)

for genre in top_5_genres:
    genre_df = (
        df_with_tempo_bins
        .filter(col("track_genre") == genre)
        .filter(col("tempo").isNotNull())
    )
    tempo_popularity = (
        genre_df.groupBy("tempo_bin")
                .agg(avg("popularity").alias("avg_popularity"), count("*").alias("n"))
                .orderBy(order_expr)
    )
    print(f"\nAnaliza tempa za zanr: {genre}")
    tempo_popularity.show(truncate=False)

#[4] ANALIZA EKSPLICITNOG SADRZAJA 
print("\nAnaliza korelacije između eksplicitnog sadrzaja i popularnosti...")

df2 = (df
    .withColumn("explicit_int", when(col("explicit").cast("boolean") == True, 1.0).otherwise(0.0))
    .withColumn("pop_dbl", col("popularity").cast("double"))
)

ok_genres = (df2.groupBy("track_genre")
    .agg(
        count("*").alias("count"),
        stddev("explicit_int").alias("explicit_std"),
        stddev("pop_dbl").alias("popularity_std"),
        avg("explicit_int").alias("explicit_share") 
    )
    .filter( (col("count") >= 2) & (col("explicit_std") > 0) & (col("popularity_std") > 0) )
)

genre_correlation = (df2.join(ok_genres.select("track_genre","count","explicit_share"), "track_genre", "inner")
    .groupBy("track_genre","count","explicit_share")
    .agg(corr(col("explicit_int"), col("pop_dbl")).alias("correlation"))
    .orderBy(col("correlation").desc())
)
print("\nKorelacija eksplictnosti i popularnosti u razlicitim zanrovima")
genre_correlation.show(truncate=False)

#[5] KOMERCIJALNI USPJEH U ODNOSU NA ZANR I DUZINU PJESAMA
print("\n10 najdužih sa visokim danceability (>0.8) vs prosjek žanra")

top10_long_dance = (
    df.filter((col("danceability") > 0.8) & col("duration_ms").isNotNull() & col("track_genre").isNotNull())
      .withColumn("duration_sec", (col("duration_ms")/1000.0))
      .orderBy(col("duration_ms").desc())
      .limit(10)
)

average_genre_popularity = df.groupBy("track_genre").agg(avg("popularity").alias("average_genre_popularity"))

comparison = (
    top10_long_dance.join(average_genre_popularity, "track_genre", "left")
      .withColumn("popularity_diff", col("popularity") - col("average_genre_popularity"))
      .withColumn("duration_mmss", format_string(
          "%d:%02d", floor(col("duration_sec")/60).cast("int"), (col("duration_sec") % 60).cast("int")
      ))
      .select("track_genre","duration_mmss", "duration_ms",
              "danceability","popularity","average_genre_popularity","popularity_diff")
      .orderBy(col("duration_ms").desc())
)

print("\nPrikaz pjesama i njihovo poredjenje sa zanrom:")
comparison.show(truncate=False)

#[6] VALENCE ZA EKSPLICITAN I NEEKSPLICITAN SADRZAJ
print("\nValence obrasci za eksplicitne i neeksplicitne pjesme kroz popularnost:")
df_opseg = (df
        .withColumn("explicit_boolean", col("explicit").cast("boolean"))
        .withColumn("popularity_norm", (col("popularity")/100).cast("double"))
        .withColumn("pop_bin_idx", when(col("popularity_norm") >= 1, 9).otherwise(floor(col("popularity_norm")*10)).cast("int"))
        .withColumn("popularity_bin", format_string("%.1f-%.1f", col("pop_bin_idx")/10.0, (col("pop_bin_idx")+1)/10.0))
)
valence = (df_opseg
      .groupBy("popularity_bin", "explicit_boolean")  
      .agg(
          count("*").alias("n"),
          avg("valence").alias("avg_valence"),
          stddev("valence").alias("valence_stddev")
      )
      .orderBy("popularity_bin", col("explicit_boolean").desc())
)
print("\nProsjecna valentnost po opsegu->0.1 i ekplicitnosti")
valence.show(truncate=False)
#uporedjivanje pjesama po eksplicitnosti
valence_explicit_non_explicit = (df_opseg
        .groupBy("popularity_bin")
        .pivot("explicit_boolean", [False, True])
        .agg(avg("valence"))
        .withColumnRenamed("false", "avg_valence_non_explicit")
        .withColumnRenamed("true", "avg_valence_explicit")
        .withColumn("diff_explicit_minus_non", col("avg_valence_explicit") - col("avg_valence_non_explicit"))
        .orderBy("popularity_bin")
)
print("\nPrikaz ekplicitnosti i neekplicitnosti kao i razlika po opsezima popularnosti velicine 0.1")
valence_explicit_non_explicit.select(
    "popularity_bin",
    round("avg_valence_non_explicit", 3).alias("non_explicit"),
    round("avg_valence_explicit", 3).alias("explict"),
    round("diff_explicit_minus_non", 3).alias("diff_explicit_minus_non")
).show(truncate = False)

#[7]DOSLJEDNOST UMJETNIKA I ZANROVSKA RAZNOLIKOST
print("\nDosljednost umjetnika i zanrovska raznolikost")

artist_solo = (df.select("artists", "track_genre", "popularity")
               .withColumn("artist", explode(split(col("artists"), r"\s*;\s*")))
               .withColumn("artist", trim(lower(col("artist"))))
               .filter(col("artist") !=""))

artist_stats = (artist_solo.groupBy("artist")
                .agg(
                    count("*").alias("n"),
                    avg("popularity").alias("avg_popularity"),
                    stddev("popularity").alias("popularity_stddev")
                ))

artist_pool = artist_stats.filter(col("popularity_stddev").isNotNull())
top_consistent = artist_pool.orderBy(col("popularity_stddev").asc_nulls_last()).limit(10)
diversity = (artist_solo.groupBy("artist")
             .agg(
                 count_distinct("track_genre").alias("genre_count"),
                 collect_set("track_genre").alias("genres")
             ))

consistent_diversity = (top_consistent.join(diversity, "artist", "left")
                        .withColumn("is_specialist", when(col("genre_count") == 1, True).otherwise(False))
                        .orderBy(col("popularity_stddev").asc_nulls_last())
                        )

print("\nUmjetnici sa najdosljednijom popularnoscu i njihova zanrovska raznolikost")
consistent_diversity.select("artist", "avg_popularity", "popularity_stddev", "genre_count", "is_specialist", "genres").show(truncate=False)

#[8] POPULARNOST INSTRUMENTALNIH I VOKALNIH ZANROVA
print("\n: Instrumentalno fokusirani i vokalno teski zanrovi")

print("\nRazdvajamo pjesme na kategorije instrumental i vocal na osnovu trazenih audio karakteristika...")
labeled_tracks = (df
    .select("track_genre", "speechiness", "instrumentalness", "acousticness", "popularity")
    .withColumn(
        "category",
        when( (col("acousticness") > 0.8) & (col("instrumentalness") > 0.8), lit("instrumental") )
        .when( (col("instrumentalness") < 0.2) & (col("speechiness") > 0.33), lit("vocal") )
        .otherwise(lit(None))
    )
    .filter(col("category").isNotNull())
)

by_genre = (labeled_tracks
    .groupBy("category", "track_genre")
    .agg(
        avg("popularity").alias("avg_popularity"),
        count("*").alias("n")
    )
)

# print("\nPo zanru i kategoriji:")
# by_genre.orderBy("track_genre", "category").show(truncate=False)

matched_pivot = (by_genre.groupBy("track_genre")
    .pivot("category", ["instrumental", "vocal"])
    .agg(first("n").alias("n"), first("avg_popularity").alias("avg_popularity"))
)

matched = (matched_pivot
    .select(
        "track_genre",
        col("instrumental_avg_popularity").alias("instr_avg_pop"),
        col("vocal_avg_popularity").alias("vocal_avg_pop"),
        col("instrumental_n").alias("n_instr"),
        col("vocal_n").alias("n_vocal")
    )
    .filter(col("instr_avg_pop").isNotNull() & col("vocal_avg_pop").isNotNull())
    .withColumn("diff_instr_minus_vocal", col("instr_avg_pop") - col("vocal_avg_pop"))
    .orderBy(col("diff_instr_minus_vocal").desc())
)
print("\nUporedno poredjenje instrumentalnih i vokalnih unutar istog žanra:")
matched.show(truncate=False)

#ZAUSTAVLJANJE SESIJE
spark.stop()