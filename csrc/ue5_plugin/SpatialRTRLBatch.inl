// Copyright 2026 The SpatialRT Team. All Rights Reserved.
// SPDX-License-Identifier: Apache-2.0
//
// High-concurrency In-Place Visibility-Masked Native UE 5.8.2 Batch Sensor (Split-Space Folding v3)
// Combines:
// 1. Reversible Task-Bubble FScene Pruning (physically unregisters distant primitives, FastGeo shells, & local lights from FScene::Primitives & FScene::Lights while keeping 100% genuine UE5 room/street geometry & lighting)
// 2. Single-Pass Multi-View Tiled FSceneViewFamilyContext (BeginRenderingViewFamily: 1 FSceneRenderer for M<=128 views directly into 1 Atlas RT)
// 3. Per-View ShowOnlyPrimitives isolation (zero inter-env ghosting across M overlapping robots & LooseItems)
// 4. Single FRHIGPUTextureReadback DMA transfer + zero-copy POSIX /dev/shm mmap.

struct alignas(64) FRLShmHeader {
  std::atomic<uint32> ReqSeq;
  std::atomic<uint32> AckSeq;
  uint32 Cmd;            // 1 = capture_tight, 2 = capture_and_tick_world, 3 = stop_loop
  uint32 NumEnvs;
  uint32 NumLinks;
  uint32 Width;
  uint32 Height;
  uint32 BytesPerPixel;  // 4 = BGRA8 (LDR sRGB), 8 = Float16RGBA (SCS_SceneColorSceneDepth)
  double PoseMs;
  double RenderSubmitMs;
  double GpuReadbackMs;
  double TotalStepMs;
  uint8 Reserved[64];
};
static_assert(sizeof(FRLShmHeader) == 128, "FRLShmHeader must be 128 bytes");

struct FParsedMeshSection {
  TArray<FVector> Pos;
  TArray<FVector> Norm;
  TArray<FVector2D> UV;
  TArray<int32> Indices;
  FLinearColor Albedo;
  int32 TexIndex = -1;
};

struct FParsedRobotLink {
  FString Name;
  int32 Parent = -1;
  TArray<FParsedMeshSection> Sections;
};

struct FPrunedPrimRecord {
  TWeakObjectPtr<UPrimitiveComponent> Comp;
  uint8 SavedFlags = 0;
};

TArray<TWeakObjectPtr<AActor>> BatchRobots;
TArray<TArray<TWeakObjectPtr<UPrimitiveComponent>>> BatchLinks;
TArray<TWeakObjectPtr<USceneCaptureComponent2D>> BatchCaps;
TArray<UTextureRenderTarget2D*> BatchRTs;
UTextureRenderTarget2D* BatchAtlasRT = nullptr;
TArray<FSceneViewStateReference> BatchViewStates;
TArray<TSet<FPrimitiveComponentId>> BatchEnvShowSets;
TArray<FPrunedPrimRecord> BatchPrunedPrims;
TArray<TWeakObjectPtr<ULightComponentBase>> BatchPrunedLights;
bool BatchScenePruned = false;
FVector BatchPrunedCenter = FVector::ZeroVector;
double BatchPrunedRadius = 0.0;
int32 BatchLastPrunedPrimCount = 0;
int32 BatchLastPrunedLightCount = 0;

TWeakObjectPtr<AActor> BatchOrigItem;
FTextureRHIRef BatchAtlasTex;
TUniquePtr<FRHIGPUTextureReadback> BatchReadback;
int BatchFd = -1;
void* BatchShmPtr = nullptr;
size_t BatchShmBytes = 0;
size_t BatchPosesOffset = 0;
size_t BatchCamsOffset = 0;
size_t BatchFramesOffset = 0;
uint32 BatchLastAck = 0;
double BatchLastActiveTime = 0.0;
int32 BatchW = 128, BatchH = 128, BatchM = 0, BatchNumLinks = 0, BatchBpp = 4;
bool BatchRGBD = false;
bool BatchUseLumen = false;
bool BatchShadows = false;
bool BatchBubbleShowOnly = true;
bool BatchUseMultiViewFamily = true;
bool BatchUseViewExtensions = true;
double BatchFOV = 78.0;
double BatchLODFactor = 2.0;
double BatchMaxViewDistCm = 0.0;
double BatchExposureBias = -1.0;

void RestorePrunedScene(UWorld* W) {
  if (!BatchScenePruned) return;
  if (IConsoleVariable* FG = IConsoleManager::Get().FindConsoleVariable(TEXT("FastGeo.Show"))) {
    FG->Set(1, ECVF_SetByCode);
  }
  for (const FPrunedPrimRecord& Rec : BatchPrunedPrims) {
    if (UPrimitiveComponent* C = Rec.Comp.Get()) {
      C->bCastHiddenShadow = (Rec.SavedFlags & 1) != 0;
      C->bAffectIndirectLightingWhileHidden = (Rec.SavedFlags & 2) != 0;
      C->bRayTracingFarField = (Rec.SavedFlags & 4) != 0;
      C->SetVisibility(true, false);
    }
  }
  BatchPrunedPrims.Reset();
  for (const auto& LPtr : BatchPrunedLights) {
    if (ULightComponentBase* LC = LPtr.Get()) {
      LC->SetVisibility(true, false);
    }
  }
  BatchPrunedLights.Reset();
  BatchScenePruned = false;
  BatchPrunedRadius = 0.0;
  if (W) {
    W->SendAllEndOfFrameUpdates();
    FlushRenderingCommands();
  }
}

void CleanupRLBatch(UWorld* W) {
  FlushRenderingCommands();
  ENQUEUE_RENDER_COMMAND(RLBatchFreeGPU)([this](FRHICommandListImmediate&) {
    BatchReadback.Reset();
    BatchAtlasTex.SafeRelease();
  });
  FlushRenderingCommands();

  for (int32 I = 0; I < BatchViewStates.Num(); ++I) {
    BatchViewStates[I].Destroy();
  }
  BatchViewStates.Reset();
  BatchEnvShowSets.Reset();

  if (BatchShmPtr && BatchShmPtr != MAP_FAILED) {
    munmap(BatchShmPtr, BatchShmBytes);
  }
  BatchShmPtr = nullptr;
  BatchShmBytes = 0;
  if (BatchFd >= 0) {
    close(BatchFd);
    BatchFd = -1;
  }

  if (BatchAtlasRT) {
    BatchAtlasRT->RemoveFromRoot();
    BatchAtlasRT = nullptr;
  }
  for (UTextureRenderTarget2D* RT : BatchRTs) {
    if (RT) {
      RT->RemoveFromRoot();
    }
  }
  BatchRTs.Reset();
  BatchCaps.Reset();
  BatchLinks.Reset();

  for (auto& A : BatchRobots) {
    if (A.IsValid()) {
      A->Destroy();
    }
  }
  BatchRobots.Reset();

  if (BatchOrigItem.IsValid()) {
    BatchOrigItem->SetActorHiddenInGame(false);
    BatchOrigItem.Reset();
  }
  if (W && W->GetGameViewport()) {
    W->GetGameViewport()->bDisableWorldRendering = false;
  }
  BatchM = 0;
  BatchNumLinks = 0;
  BatchLastAck = 0;
}

bool InitRLBatch(UWorld* W) {
  CleanupRLBatch(W);

  const int32 M = Request->GetIntegerField(TEXT("num_envs"));
  const int32 ReqW = Request->GetIntegerField(TEXT("width"));
  const int32 ReqH = Request->GetIntegerField(TEXT("height"));
  if (M < 1 || M > 128 || ReqW < 32 || ReqW > 1024 || ReqH < 32 || ReqH > 1024) {
    return false;
  }
  BatchM = M;
  BatchW = ReqW;
  BatchH = ReqH;

  BatchFOV = 78.0;
  Request->TryGetNumberField(TEXT("fov"), BatchFOV);
  BatchRGBD = false;
  Request->TryGetBoolField(TEXT("rgbd"), BatchRGBD);
  BatchBpp = BatchRGBD ? 8 : 4;

  BatchUseLumen = false;
  Request->TryGetBoolField(TEXT("use_lumen"), BatchUseLumen);
  BatchShadows = BatchUseLumen;
  Request->TryGetBoolField(TEXT("shadows"), BatchShadows);
  BatchLODFactor = BatchUseLumen ? 1.0 : 2.0;
  Request->TryGetNumberField(TEXT("lod_factor"), BatchLODFactor);
  BatchMaxViewDistCm = 0.0;
  Request->TryGetNumberField(TEXT("max_view_dist_cm"), BatchMaxViewDistCm);
  BatchExposureBias = BatchUseLumen ? -2.10 : -1.05;
  FString BiasStr;
  if (FFileHelper::LoadFileToString(BiasStr, *(Dir / TEXT("exposure.txt")))) {
    BatchExposureBias = FCString::Atof(*BiasStr);
  }
  Request->TryGetNumberField(TEXT("exposure_bias"), BatchExposureBias);

  BatchBubbleShowOnly = true;
  Request->TryGetBoolField(TEXT("bubble_show_only"), BatchBubbleShowOnly);
  double BubbleShowRadiusCm = 1600.0;
  Request->TryGetNumberField(TEXT("bubble_show_radius_cm"), BubbleShowRadiusCm);
  bool bKeepFastGeo = false;
  Request->TryGetBoolField(TEXT("keep_fastgeo"), bKeepFastGeo);

  FVector BubbleCenterCm = Lens.IsValid() ? Lens->GetActorLocation() : FVector::ZeroVector;
  if (Request->HasField(TEXT("bubble_center_cm"))) {
    BubbleCenterCm = GetVec(Request, TEXT("bubble_center_cm"));
  }

  if (BatchScenePruned && (!BatchBubbleShowOnly || !BatchPrunedCenter.Equals(BubbleCenterCm, 50.0) || FMath::Abs(BatchPrunedRadius - BubbleShowRadiusCm) > 50.0)) {
    RestorePrunedScene(W);
  }

  BatchUseMultiViewFamily = (!BatchRGBD && !BatchUseLumen);
  Request->TryGetBoolField(TEXT("multi_view_family"), BatchUseMultiViewFamily);
  if (BatchRGBD || BatchUseLumen) {
    BatchUseMultiViewFamily = false;
  }
  BatchUseViewExtensions = true;
  Request->TryGetBoolField(TEXT("use_view_extensions"), BatchUseViewExtensions);

  bool bHasRobot = true;
  Request->TryGetBoolField(TEXT("has_robot"), bHasRobot);

  TArray<UTexture2D*> SharedTextures;
  TArray<FParsedRobotLink> ParsedLinks;
  UMaterialInterface* BaseMat = LoadObject<UMaterialInterface>(nullptr, TEXT("/Engine/BasicShapes/BasicShapeMaterial.BasicShapeMaterial"));
  UMaterialInterface* TexMat = LoadObject<UMaterialInterface>(nullptr, TEXT("/InterchangeAssets/gltf/MaterialInstances/MI_Default_Opaque.MI_Default_Opaque"));
  if (!TexMat) TexMat = BaseMat;
  TArray<FMaterialParameterInfo> MatParams;
  TArray<FGuid> MatGuids;
  if (BaseMat) BaseMat->GetAllVectorParameterInfo(MatParams, MatGuids);

  if (bHasRobot) {
    const FString MeshFile = Dir / TEXT("robot-mesh.bin");
    TArray<uint8> Bytes;
    if (!FFileHelper::LoadFileToArray(Bytes, *MeshFile)) return false;
    FMemoryReader R(Bytes);
    uint32 Magic = 0;
    int32 NLinks = 0;
    R << Magic << NLinks;
    if (Magic != 0x33415243 || NLinks < 1 || NLinks > 512) return false;
    int32 TexCount = 0;
    R << TexCount;
    if (TexCount < 0 || TexCount > 256) return false;
    for (int32 I = 0; I < TexCount; ++I) {
      int32 TX = 0, TY = 0;
      R << TX << TY;
      const int64 TSize = int64(TX) * TY * 4;
      if (TX < 1 || TY < 1 || TX > 8192 || TY > 8192 || TSize > R.TotalSize() - R.Tell()) return false;
      UTexture2D* T = UTexture2D::CreateTransient(TX, TY, PF_B8G8R8A8, NAME_None, TConstArrayView64<uint8>(Bytes.GetData() + R.Tell(), TSize));
      if (!T) return false;
      R.Seek(R.Tell() + TSize);
      SharedTextures.Add(T);
    }
    ParsedLinks.Reserve(NLinks);
    for (int32 L = 0; L < NLinks; ++L) {
      int32 NameSize = 0, Parent = -1, Sections = 0;
      R << NameSize << Parent << Sections;
      if (R.IsError() || NameSize < 1 || NameSize > 240 || NameSize > R.TotalSize() - R.Tell() || Parent >= L || Parent < -1 || Sections < 0 || Sections > 1024) return false;
      TArray<ANSICHAR> RawName;
      RawName.SetNumZeroed(NameSize + 1);
      R.Serialize(RawName.GetData(), NameSize);
      FParsedRobotLink PL;
      PL.Name = UTF8_TO_TCHAR(RawName.GetData());
      PL.Parent = Parent;
      for (int32 S = 0; S < Sections; ++S) {
        int32 V = 0, F = 0, Tex = -1;
        float CR = 1, CG = 1, CB = 1, CA = 1;
        R << V << F << CR << CG << CB << CA << Tex;
        if (Tex < -1 || Tex >= TexCount || R.IsError() || V < 3 || V > 3000000 || F < 1 || F > 3000000 || int64(V) * 32 + int64(F) * 12 > R.TotalSize() - R.Tell()) return false;
        FParsedMeshSection Sec;
        Sec.Albedo = FLinearColor(CR, CG, CB, CA);
        Sec.TexIndex = Tex;
        Sec.Pos.Reserve(V);
        Sec.Norm.Reserve(V);
        Sec.UV.Reserve(V);
        for (int32 I = 0; I < V; ++I) {
          float A[8];
          R.Serialize(A, sizeof(A));
          Sec.Pos.Emplace(A[0], A[1], A[2]);
          Sec.Norm.Emplace(A[3], A[4], A[5]);
          Sec.UV.Emplace(A[6], A[7]);
        }
        Sec.Indices.SetNumUninitialized(F * 3);
        R.Serialize(Sec.Indices.GetData(), F * 12);
        PL.Sections.Add(MoveTemp(Sec));
      }
      ParsedLinks.Add(MoveTemp(PL));
    }
    if (R.IsError() || R.Tell() != R.TotalSize()) return false;
  }

  UStaticMeshComponent* OrigItemSMC = nullptr;
  FString ItemId;
  if (Request->TryGetStringField(TEXT("item_id"), ItemId) && !ItemId.IsEmpty()) {
    AActor* FoundItem = Body(W, ItemId);
    if (FoundItem) {
      OrigItemSMC = FoundItem->FindComponentByClass<UStaticMeshComponent>();
      if (OrigItemSMC && OrigItemSMC->GetStaticMesh()) {
        if (auto* RC = Cast<UPrimitiveComponent>(FoundItem->GetRootComponent())) {
          RC->SetSimulatePhysics(false);
        }
        FoundItem->SetActorHiddenInGame(true);
        BatchOrigItem = FoundItem;
      } else {
        OrigItemSMC = nullptr;
      }
    }
  }

  BatchRobots.Reserve(M);
  BatchLinks.SetNum(M);
  TSet<UPrimitiveComponent*> AllBatchLinkPtrs;
  for (int32 K = 0; K < M; ++K) {
    FActorSpawnParameters SpawnArgs;
    SpawnArgs.ObjectFlags = RF_Transient;
    AActor* EnvActor = W->SpawnActor<AActor>(BubbleCenterCm, FRotator::ZeroRotator, SpawnArgs);
    auto* Root = NewObject<USceneComponent>(EnvActor);
    EnvActor->AddInstanceComponent(Root);
    EnvActor->SetRootComponent(Root);
    Root->SetMobility(EComponentMobility::Movable);
    Root->RegisterComponent();

    for (int32 L = 0; L < ParsedLinks.Num(); ++L) {
      const auto& PL = ParsedLinks[L];
      auto* PMC = NewObject<UProceduralMeshComponent>(EnvActor);
      EnvActor->AddInstanceComponent(PMC);
      PMC->SetMobility(EComponentMobility::Movable);
      PMC->SetupAttachment(PL.Parent < 0 ? Root : BatchLinks[K][PL.Parent].Get());
      PMC->SetCollisionEnabled(ECollisionEnabled::NoCollision);
      PMC->SetCanEverAffectNavigation(false);
      PMC->bCastHiddenShadow = false;
      PMC->SetAffectDynamicIndirectLighting(false);
      PMC->SetAffectDistanceFieldLighting(false);
      PMC->SetBoundsScale(4.0f);
      PMC->RegisterComponent();
      for (int32 S = 0; S < PL.Sections.Num(); ++S) {
        const auto& Sec = PL.Sections[S];
        PMC->CreateMeshSection_LinearColor(S, Sec.Pos, Sec.Indices, Sec.Norm, Sec.UV, {}, {}, false);
        if (auto* MID = UMaterialInstanceDynamic::Create(Sec.TexIndex >= 0 ? TexMat : BaseMat, PMC)) {
          if (Sec.TexIndex >= 0) {
            MID->SetTextureParameterValue(TEXT("BaseColorTexture"), SharedTextures[Sec.TexIndex]);
            MID->SetVectorParameterValue(TEXT("BaseColorFactor"), Sec.Albedo);
            MID->SetVectorParameterValue(TEXT("BaseColorFactor_RGB"), Sec.Albedo);
          } else {
            for (const auto& P : MatParams) MID->SetVectorParameterValue(P.Name, Sec.Albedo);
          }
          PMC->SetMaterial(S, MID);
        }
      }
      BatchLinks[K].Add(PMC);
      AllBatchLinkPtrs.Add(PMC);
    }

    if (OrigItemSMC) {
      auto* ItemComp = NewObject<UStaticMeshComponent>(EnvActor);
      EnvActor->AddInstanceComponent(ItemComp);
      ItemComp->SetMobility(EComponentMobility::Movable);
      ItemComp->SetupAttachment(Root);
      ItemComp->bDisallowNanite = true;
      ItemComp->SetStaticMesh(OrigItemSMC->GetStaticMesh());
      for (int32 MI = 0; MI < OrigItemSMC->GetNumMaterials(); ++MI) {
        if (auto* Mat = OrigItemSMC->GetMaterial(MI)) {
          ItemComp->SetMaterial(MI, Mat);
        }
      }
      ItemComp->SetWorldScale3D(OrigItemSMC->GetComponentScale());
      ItemComp->SetCollisionEnabled(ECollisionEnabled::NoCollision);
      ItemComp->SetCanEverAffectNavigation(false);
      ItemComp->bCastHiddenShadow = false;
      ItemComp->SetAffectDynamicIndirectLighting(false);
      ItemComp->SetAffectDistanceFieldLighting(false);
      ItemComp->SetBoundsScale(4.0f);
      ItemComp->RegisterComponent();
      BatchLinks[K].Add(ItemComp);
      AllBatchLinkPtrs.Add(ItemComp);
    }

    BatchRobots.Add(EnvActor);
  }

  W->SendAllEndOfFrameUpdates();
  FlushRenderingCommands();

  BatchNumLinks = BatchLinks[0].Num();

  // Build analytical Task-Bubble ShowOnly component & PrimitiveSceneId sets
  TArray<UPrimitiveComponent*> SharedBubbleComps;
  TSet<FPrimitiveComponentId> SharedBubblePrimIds;
  TSet<UPrimitiveComponent*> SharedBubbleCompSet;
  TSet<AActor*> ExcludedActors;
  for (int32 K = 0; K < M; ++K) {
    if (BatchRobots[K].IsValid()) ExcludedActors.Add(BatchRobots[K].Get());
  }
  if (BatchOrigItem.IsValid()) ExcludedActors.Add(BatchOrigItem.Get());
  if (Robot.IsValid()) ExcludedActors.Add(Robot.Get());
  if (APawn* P = W->GetFirstPlayerController() ? W->GetFirstPlayerController()->GetPawn() : nullptr) {
    ExcludedActors.Add(P);
  }

  auto AddActorPrims = [&](AActor* A) {
    if (!A || ExcludedActors.Contains(A) || A->IsHidden()) return;
    TInlineComponentArray<UPrimitiveComponent*> Comps(A);
    for (UPrimitiveComponent* C : Comps) {
      if (!C || !C->IsRegistered() || C->bHiddenInGame || !C->IsVisible()) continue;
      const FPrimitiveComponentId Pid = C->GetPrimitiveSceneId();
      if (Pid.IsValid() && !SharedBubblePrimIds.Contains(Pid)) {
        SharedBubblePrimIds.Add(Pid);
        SharedBubbleComps.Add(C);
        SharedBubbleCompSet.Add(C);
      }
    }
  };

  if (BatchBubbleShowOnly) {
    if (AActor* SA = SiteActor(W)) {
      if (ALevelInstance* LI = Cast<ALevelInstance>(SA)) {
        if (ULevel* Lvl = LI->GetLoadedLevel()) {
          for (AActor* SubA : Lvl->Actors) AddActorPrims(SubA);
        }
      } else {
        AddActorPrims(SA);
      }
    }
    const FBox BubbleBox = FBox::BuildAABB(BubbleCenterCm, FVector(BubbleShowRadiusCm));
    for (TActorIterator<AActor> It(W); It; ++It) {
      AActor* A = *It;
      if (!A || ExcludedActors.Contains(A) || A->IsHidden()) continue;
      TInlineComponentArray<UPrimitiveComponent*> Comps(A);
      for (UPrimitiveComponent* C : Comps) {
        if (!C || !C->IsRegistered() || C->bHiddenInGame || !C->IsVisible()) continue;
        if (C->Bounds.SphereRadius > 6500.0f) continue;
        if (!C->Bounds.GetBox().Intersect(BubbleBox)) continue;
        const FPrimitiveComponentId Pid = C->GetPrimitiveSceneId();
        if (Pid.IsValid() && !SharedBubblePrimIds.Contains(Pid)) {
          SharedBubblePrimIds.Add(Pid);
          SharedBubbleComps.Add(C);
          SharedBubbleCompSet.Add(C);
        }
      }
    }

    // Physically unregister distant primitives, FastGeo shells, & local lights from FScene (once per site/bubble!)
    if (!BatchScenePruned) {
      if (!bKeepFastGeo) {
        if (IConsoleVariable* FG = IConsoleManager::Get().FindConsoleVariable(TEXT("FastGeo.Show"))) {
          FG->Set(0, ECVF_SetByCode);
        }
      }
      BatchPrunedPrims.Reset();
      BatchPrunedLights.Reset();
      for (TObjectIterator<UPrimitiveComponent> It; It; ++It) {
        UPrimitiveComponent* C = *It;
        if (!C || C->GetWorld() != W || !C->IsRegistered()) continue;
        if (SharedBubbleCompSet.Contains(C) || AllBatchLinkPtrs.Contains(C)) continue;
        if (!C->IsVisible() && !C->bCastHiddenShadow && !C->bAffectIndirectLightingWhileHidden && !C->bRayTracingFarField) continue;
        FPrunedPrimRecord Rec;
        Rec.Comp = C;
        Rec.SavedFlags = (C->bCastHiddenShadow ? 1 : 0) | (C->bAffectIndirectLightingWhileHidden ? 2 : 0) | (C->bRayTracingFarField ? 4 : 0);
        C->bCastHiddenShadow = false;
        C->bAffectIndirectLightingWhileHidden = false;
        C->bRayTracingFarField = false;
        C->SetVisibility(false, false);
        BatchPrunedPrims.Add(Rec);
      }
      const double LightKeepRadSq = FMath::Square(BubbleShowRadiusCm + 1800.0);
      for (TObjectIterator<ULightComponentBase> It; It; ++It) {
        ULightComponentBase* LC = *It;
        if (!LC || LC->GetWorld() != W || !LC->IsRegistered()) continue;
        if (USkyLightComponent* Sky = Cast<USkyLightComponent>(LC)) {
          Sky->bRealTimeCapture = false;
          continue;
        }
        if (LC->IsA<UDirectionalLightComponent>()) continue;
        if (!LC->IsVisible()) continue;
        if (FVector::DistSquared(LC->GetComponentLocation(), BubbleCenterCm) > LightKeepRadSq) {
          LC->SetVisibility(false, false);
          BatchPrunedLights.Add(LC);
        }
      }
      for (TObjectIterator<USceneCaptureComponent> It; It; ++It) {
        USceneCaptureComponent* SCC = *It;
        if (SCC && SCC->GetWorld() == W && SCC->bCaptureEveryFrame) {
          SCC->bCaptureEveryFrame = false;
        }
      }
      BatchScenePruned = true;
      BatchPrunedCenter = BubbleCenterCm;
      BatchPrunedRadius = BubbleShowRadiusCm;
      BatchLastPrunedPrimCount = BatchPrunedPrims.Num();
      BatchLastPrunedLightCount = BatchPrunedLights.Num();
      W->SendAllEndOfFrameUpdates();
      FlushRenderingCommands();
    }
  }

  BatchEnvShowSets.SetNum(M);
  for (int32 K = 0; K < M; ++K) {
    BatchEnvShowSets[K] = SharedBubblePrimIds;
    for (int32 L = 0; L < BatchLinks[K].Num(); ++L) {
      if (UPrimitiveComponent* RC = BatchLinks[K][L].Get()) {
        const FPrimitiveComponentId Pid = RC->GetPrimitiveSceneId();
        if (Pid.IsValid()) {
          BatchEnvShowSets[K].Add(Pid);
        }
      }
    }
  }

  const EPixelFormat PixFmt = BatchRGBD ? PF_FloatRGBA : PF_B8G8R8A8;
  const ESceneCaptureSource CapSrc = BatchRGBD ? SCS_SceneColorSceneDepth : SCS_FinalColorLDR;

  if (BatchUseMultiViewFamily) {
    const int32 Cols = FMath::Min(M, 8);
    const int32 Rows = (M + Cols - 1) / Cols;
    BatchAtlasRT = NewObject<UTextureRenderTarget2D>(GetTransientPackage());
    BatchAtlasRT->AddToRoot();
    BatchAtlasRT->ClearColor = FLinearColor::Black;
    BatchAtlasRT->bAutoGenerateMips = false;
    BatchAtlasRT->TargetGamma = 2.2f;
    BatchAtlasRT->InitCustomFormat(Cols * BatchW, Rows * BatchH, PF_B8G8R8A8, false);
    BatchAtlasRT->UpdateResourceImmediate(true);

    BatchViewStates.SetNum(M);
    for (int32 K = 0; K < M; ++K) {
      BatchViewStates[K].Allocate(W->GetFeatureLevel());
    }
  } else {
    BatchRTs.Reserve(M);
    BatchCaps.Reserve(M);
    for (int32 K = 0; K < M; ++K) {
      AActor* OwnerActor = BatchRobots[K].Get();
      auto* RT = NewObject<UTextureRenderTarget2D>(GetTransientPackage());
      RT->AddToRoot();
      RT->ClearColor = FLinearColor::Black;
      RT->bAutoGenerateMips = false;
      RT->InitCustomFormat(BatchW, BatchH, PixFmt, BatchRGBD);
      RT->UpdateResourceImmediate(true);
      BatchRTs.Add(RT);

      auto* Cap = NewObject<USceneCaptureComponent2D>(OwnerActor);
      OwnerActor->AddInstanceComponent(Cap);
      Cap->SetupAttachment(OwnerActor->GetRootComponent());
      Cap->SetMobility(EComponentMobility::Movable);
      Cap->bCaptureEveryFrame = false;
      Cap->bCaptureOnMovement = false;
      Cap->bAlwaysPersistRenderingState = true;
      Cap->bUseRayTracingIfEnabled = false;
      Cap->FOVAngle = float(BatchFOV);
      Cap->TextureTarget = RT;
      Cap->CaptureSource = CapSrc;
      Cap->LODDistanceFactor = float(BatchLODFactor);
      if (BatchMaxViewDistCm > 0.0) {
        Cap->MaxViewDistanceOverride = float(BatchMaxViewDistCm);
      }

      Cap->ShowFlags.SetMotionBlur(false);
      Cap->ShowFlags.SetTemporalAA(false);
      Cap->ShowFlags.SetAntiAliasing(false);
      Cap->ShowFlags.SetBloom(false);
      Cap->ShowFlags.SetEyeAdaptation(false);
      Cap->ShowFlags.SetLensFlares(false);
      Cap->ShowFlags.SetVignette(false);
      Cap->ShowFlags.SetGrain(false);
      Cap->ShowFlags.SetVolumetricFog(false);
      if (BatchBubbleShowOnly) {
        Cap->ShowFlags.SetAtmosphere(false);
      }
      Cap->ShowFlags.SetDynamicShadows(BatchShadows);
      Cap->ShowFlags.SetLumenGlobalIllumination(BatchUseLumen);
      Cap->ShowFlags.SetLumenReflections(BatchUseLumen);
      Cap->ShowFlags.SetAmbientOcclusion(BatchUseLumen);

      Cap->PostProcessSettings.bOverride_AutoExposureMethod = true;
      Cap->PostProcessSettings.AutoExposureMethod = AEM_Manual;
      Cap->PostProcessSettings.bOverride_AutoExposureApplyPhysicalCameraExposure = true;
      Cap->PostProcessSettings.AutoExposureApplyPhysicalCameraExposure = false;
      Cap->PostProcessSettings.bOverride_AutoExposureBias = true;
      Cap->PostProcessSettings.AutoExposureBias = float(BatchExposureBias);
      Cap->PostProcessSettings.bOverride_DynamicGlobalIlluminationMethod = true;
      Cap->PostProcessSettings.DynamicGlobalIlluminationMethod = BatchUseLumen ? EDynamicGlobalIlluminationMethod::Lumen : EDynamicGlobalIlluminationMethod::None;
      Cap->PostProcessSettings.bOverride_ReflectionMethod = true;
      Cap->PostProcessSettings.ReflectionMethod = BatchUseLumen ? EReflectionMethod::Lumen : EReflectionMethod::None;

      if (BatchBubbleShowOnly) {
        Cap->PrimitiveRenderMode = ESceneCapturePrimitiveRenderMode::PRM_UseShowOnlyList;
        for (UPrimitiveComponent* SC : SharedBubbleComps) {
          Cap->ShowOnlyComponent(SC);
        }
        for (int32 L = 0; L < BatchLinks[K].Num(); ++L) {
          if (UPrimitiveComponent* RC = BatchLinks[K][L].Get()) {
            Cap->ShowOnlyComponent(RC);
          }
        }
      } else {
        Cap->PrimitiveRenderMode = ESceneCapturePrimitiveRenderMode::PRM_RenderScenePrimitives;
        for (int32 J = 0; J < M; ++J) {
          if (J != K && BatchRobots[J].IsValid()) {
            Cap->HiddenActors.Add(BatchRobots[J].Get());
            Cap->HideActorComponents(BatchRobots[J].Get(), false);
          }
        }
        if (BatchOrigItem.IsValid()) {
          Cap->HiddenActors.Add(BatchOrigItem.Get());
          Cap->HideActorComponents(BatchOrigItem.Get(), false);
        }
        if (Robot.IsValid()) {
          Cap->HiddenActors.Add(Robot.Get());
          Cap->HideActorComponents(Robot.Get(), false);
        }
        if (APawn* P = W->GetFirstPlayerController() ? W->GetFirstPlayerController()->GetPawn() : nullptr) {
          Cap->HiddenActors.Add(P);
        }
      }

      Cap->RegisterComponent();
      BatchCaps.Add(Cap);
    }
  }

  auto Align64 = [](size_t X) -> size_t { return (X + 63ull) & ~63ull; };
  BatchPosesOffset = sizeof(FRLShmHeader);
  const size_t PosesBytes = size_t(M) * size_t(BatchNumLinks) * 7ull * sizeof(float);
  BatchCamsOffset = Align64(BatchPosesOffset + PosesBytes);
  const size_t CamsBytes = size_t(M) * 6ull * sizeof(float);
  BatchFramesOffset = Align64(BatchCamsOffset + CamsBytes);
  const size_t FramesBytes = size_t(M) * size_t(BatchH) * size_t(BatchW) * size_t(BatchBpp);
  BatchShmBytes = Align64(BatchFramesOffset + FramesBytes);

  const FString ShmPath = Dir / TEXT("rl_batch.shm");
  FTCHARToUTF8 PathUtf8(*ShmPath);
  BatchFd = open(PathUtf8.Get(), O_CREAT | O_RDWR | O_TRUNC, 0666);
  if (BatchFd < 0) {
    CleanupRLBatch(W);
    return false;
  }
  if (ftruncate(BatchFd, off_t(BatchShmBytes)) != 0) {
    CleanupRLBatch(W);
    return false;
  }
  BatchShmPtr = mmap(nullptr, BatchShmBytes, PROT_READ | PROT_WRITE, MAP_SHARED, BatchFd, 0);
  if (!BatchShmPtr || BatchShmPtr == MAP_FAILED) {
    BatchShmPtr = nullptr;
    CleanupRLBatch(W);
    return false;
  }
  FMemory::Memzero(BatchShmPtr, BatchShmBytes);
  auto* Hdr = reinterpret_cast<FRLShmHeader*>(BatchShmPtr);
  Hdr->ReqSeq.store(0, std::memory_order_relaxed);
  Hdr->AckSeq.store(0, std::memory_order_relaxed);
  Hdr->Cmd = 0;
  Hdr->NumEnvs = uint32(BatchM);
  Hdr->NumLinks = uint32(BatchNumLinks);
  Hdr->Width = uint32(BatchW);
  Hdr->Height = uint32(BatchH);
  Hdr->BytesPerPixel = uint32(BatchBpp);

  Reply->SetStringField(TEXT("shm_path"), ShmPath);
  Reply->SetNumberField(TEXT("shm_bytes"), double(BatchShmBytes));
  Reply->SetNumberField(TEXT("poses_offset"), double(BatchPosesOffset));
  Reply->SetNumberField(TEXT("cams_offset"), double(BatchCamsOffset));
  Reply->SetNumberField(TEXT("frames_offset"), double(BatchFramesOffset));
  Reply->SetNumberField(TEXT("num_envs"), BatchM);
  Reply->SetNumberField(TEXT("num_links"), BatchNumLinks);
  Reply->SetNumberField(TEXT("bytes_per_pixel"), BatchBpp);
  Reply->SetNumberField(TEXT("shared_bubble_primitives"), SharedBubblePrimIds.Num());
  Reply->SetNumberField(TEXT("pruned_distant_primitives"), BatchLastPrunedPrimCount);
  Reply->SetNumberField(TEXT("pruned_distant_lights"), BatchLastPrunedLightCount);
  Reply->SetBoolField(TEXT("multi_view_family"), BatchUseMultiViewFamily);
  return true;
}

void StepRLBatch(UWorld* W) {
  if (!BatchShmPtr || BatchM < 1 || !W || !W->Scene) return;
  auto* Hdr = reinterpret_cast<FRLShmHeader*>(BatchShmPtr);
  const float* PoseBuf = reinterpret_cast<const float*>(reinterpret_cast<const uint8*>(BatchShmPtr) + BatchPosesOffset);
  const float* CamBuf = reinterpret_cast<const float*>(reinterpret_cast<const uint8*>(BatchShmPtr) + BatchCamsOffset);
  uint8* OutBuf = reinterpret_cast<uint8*>(BatchShmPtr) + BatchFramesOffset;

  const double T0 = FPlatformTime::Seconds();

  for (int32 K = 0; K < BatchM; ++K) {
    if (BatchNumLinks > 0) {
      const float* EnvLinks = PoseBuf + size_t(K) * size_t(BatchNumLinks) * 7ull;
      for (int32 L = 0; L < BatchNumLinks; ++L) {
        if (UPrimitiveComponent* SC = BatchLinks[K][L].Get()) {
          const float* A = EnvLinks + size_t(L) * 7ull;
          const FVector P(A[0], A[1], A[2]);
          const FQuat Q(A[3], A[4], A[5], A[6]);
          SC->SetWorldLocationAndRotation(P, Q, false, nullptr, ETeleportType::TeleportPhysics);
        }
      }
    }
    if (!BatchUseMultiViewFamily && K < BatchCaps.Num()) {
      if (USceneCaptureComponent2D* Cap = BatchCaps[K].Get()) {
        const float* C = CamBuf + size_t(K) * 6ull;
        Cap->SetWorldLocationAndRotation(FVector(C[0], C[1], C[2]), FRotator(C[3], C[4], C[5]), false, nullptr, ETeleportType::TeleportPhysics);
      }
    }
  }

  const double T1 = FPlatformTime::Seconds();
  const int32 LocalM = BatchM;
  const int32 LocalW = BatchW;
  const int32 LocalH = BatchH;
  const int32 LocalBpp = BatchBpp;
  const int32 Cols = FMath::Min(LocalM, 8);
  const int32 Rows = (LocalM + Cols - 1) / Cols;
  const int32 AtlasW = Cols * LocalW;
  const int32 AtlasH = Rows * LocalH;

  if (BatchUseMultiViewFamily && BatchAtlasRT) {
    FTextureRenderTargetResource* AtlasRes = BatchAtlasRT->GameThread_GetRenderTargetResource();
    FEngineShowFlags ShowFlags(ESFIM_Game);
    ShowFlags.SetMotionBlur(false);
    ShowFlags.SetTemporalAA(false);
    ShowFlags.SetAntiAliasing(false);
    ShowFlags.SetBloom(false);
    ShowFlags.SetEyeAdaptation(false);
    ShowFlags.SetLensFlares(false);
    ShowFlags.SetVignette(false);
    ShowFlags.SetGrain(false);
    ShowFlags.SetScreenPercentage(false);
    ShowFlags.SetVolumetricFog(false);
    if (BatchBubbleShowOnly) {
      ShowFlags.SetAtmosphere(false);
    }
    ShowFlags.SetDynamicShadows(BatchShadows);
    ShowFlags.SetLumenGlobalIllumination(false);
    ShowFlags.SetLumenReflections(false);
    ShowFlags.SetAmbientOcclusion(false);
    ShowFlags.SetDistanceFieldAO(false);

    FSceneViewFamilyContext ViewFamily(
      FSceneViewFamily::ConstructionValues(AtlasRes, W->Scene, ShowFlags)
        .SetTime(FGameTime::GetTimeSinceAppStart())
        .SetRealtimeUpdate(true)
        .SetResolveScene(true)
    );
    ViewFamily.EngineShowFlags.ScreenPercentage = false;
    ViewFamily.SetScreenPercentageInterface(new FLegacyScreenPercentageDriver(ViewFamily, 1.0f));
    if (BatchUseViewExtensions && GEngine && GEngine->ViewExtensions) {
      FSceneViewExtensionContext ExtCtx(W->Scene);
      ViewFamily.ViewExtensions = GEngine->ViewExtensions->GatherActiveExtensions(ExtCtx);
    }

    const float HalfXFOV = FMath::DegreesToRadians(float(BatchFOV) * 0.5f);
    const float Aspect = float(LocalW) / float(LocalH);
    const float HalfYFOV = FMath::Atan(FMath::Tan(HalfXFOV) / Aspect);
    const FMatrix ProjMat = FReversedZPerspectiveMatrix(HalfXFOV, HalfYFOV, 1.0f, 1.0f, GNearClippingPlane, GNearClippingPlane);
    const FMatrix AxisPerm(
      FPlane(0, 0, 1, 0),
      FPlane(1, 0, 0, 0),
      FPlane(0, 1, 0, 0),
      FPlane(0, 0, 0, 1)
    );

    TArray<FSceneView*, TInlineAllocator<128>> AddedViews;
    for (int32 K = 0; K < LocalM; ++K) {
      const float* C = CamBuf + size_t(K) * 6ull;
      const FVector ViewLoc(C[0], C[1], C[2]);
      const FRotator ViewRot(C[3], C[4], C[5]);
      const int32 TileX = (K % Cols) * LocalW;
      const int32 TileY = (K / Cols) * LocalH;

      FSceneViewInitOptions Opts;
      Opts.ViewFamily = &ViewFamily;
      Opts.SetViewRectangle(FIntRect(TileX, TileY, TileX + LocalW, TileY + LocalH));
      Opts.SceneViewStateInterface = BatchViewStates[K].GetReference();
      Opts.ViewOrigin = ViewLoc;
      Opts.ViewLocation = ViewLoc;
      Opts.ViewRotation = ViewRot;
      Opts.ViewRotationMatrix = FInverseRotationMatrix(ViewRot) * AxisPerm;
      Opts.ProjectionMatrix = ProjMat;
      Opts.BackgroundColor = FLinearColor::Black;
      Opts.FOV = float(BatchFOV);
      Opts.DesiredFOV = float(BatchFOV);
      Opts.LODDistanceFactor = float(BatchLODFactor);
      if (BatchMaxViewDistCm > 0.0) {
        Opts.OverrideFarClippingPlaneDistance = float(BatchMaxViewDistCm);
      }

      FSceneView* V = new FSceneView(Opts);
      if (BatchBubbleShowOnly) {
        V->ShowOnlyPrimitives = BatchEnvShowSets[K];
      } else {
        for (int32 J = 0; J < LocalM; ++J) {
          if (J != K) {
            for (int32 L = 0; L < BatchLinks[J].Num(); ++L) {
              if (UPrimitiveComponent* HC = BatchLinks[J][L].Get()) {
                V->HiddenPrimitives.Add(HC->GetPrimitiveSceneId());
              }
            }
          }
        }
      }

      V->StartFinalPostprocessSettings(ViewLoc);
      V->FinalPostProcessSettings.bOverride_AutoExposureMethod = true;
      V->FinalPostProcessSettings.AutoExposureMethod = AEM_Manual;
      V->FinalPostProcessSettings.bOverride_AutoExposureApplyPhysicalCameraExposure = true;
      V->FinalPostProcessSettings.AutoExposureApplyPhysicalCameraExposure = false;
      V->FinalPostProcessSettings.bOverride_AutoExposureBias = true;
      V->FinalPostProcessSettings.AutoExposureBias = float(BatchExposureBias);
      V->FinalPostProcessSettings.bOverride_DynamicGlobalIlluminationMethod = true;
      V->FinalPostProcessSettings.DynamicGlobalIlluminationMethod = EDynamicGlobalIlluminationMethod::None;
      V->FinalPostProcessSettings.bOverride_ReflectionMethod = true;
      V->FinalPostProcessSettings.ReflectionMethod = EReflectionMethod::None;
      V->FinalPostProcessSettings.VignetteIntensity = 0.0f;
      V->FinalPostProcessSettings.MotionBlurAmount = 0.0f;
      V->EndFinalPostprocessSettings(Opts);

      ViewFamily.Views.Add(ViewFamily.Views.Num() >= 0 ? V : V);
      AddedViews.Add(V);
    }

    for (const FSceneViewExtensionRef& Ext : ViewFamily.ViewExtensions) {
      Ext->SetupViewFamily(ViewFamily);
    }
    for (FSceneView* V : AddedViews) {
      for (const FSceneViewExtensionRef& Ext : ViewFamily.ViewExtensions) {
        Ext->SetupView(ViewFamily, *V);
      }
    }

    if (Hdr->Cmd == 99u && GEngine) {
      GEngine->Exec(W, TEXT("ProfileGPU"));
    }

    FCanvas Canvas(AtlasRes, nullptr, W, W->GetFeatureLevel(), FCanvas::CDM_DeferDrawing, 1.0f);
    GetRendererModule().BeginRenderingViewFamily(&Canvas, &ViewFamily);

    const double T2 = FPlatformTime::Seconds();
    double T_RTDone = T2;

    ENQUEUE_RENDER_COMMAND(RLBatchMultiViewReadback)(
      [this, AtlasRes, OutBuf, LocalM, LocalW, LocalH, LocalBpp, Cols, AtlasW, AtlasH, &T_RTDone](FRHICommandListImmediate& RHICmdList) {
        T_RTDone = FPlatformTime::Seconds();
        if (!AtlasRes) return;
        FTextureRHIRef SrcAtlas = AtlasRes->GetRenderTargetTexture();
        if (!SrcAtlas.IsValid()) return;
        if (!BatchReadback.IsValid()) {
          BatchReadback = MakeUnique<FRHIGPUTextureReadback>(TEXT("RLBatchReadback"));
        }
        RHICmdList.Transition(FRHITransitionInfo(SrcAtlas, ERHIAccess::Unknown, ERHIAccess::CopySrc));
        BatchReadback->EnqueueCopy(RHICmdList, SrcAtlas, FIntVector::ZeroValue, 0, FIntVector(AtlasW, AtlasH, 1));
        RHICmdList.Transition(FRHITransitionInfo(SrcAtlas, ERHIAccess::CopySrc, ERHIAccess::SRVMask));
        RHICmdList.SubmitAndBlockUntilGPUIdle();

        int32 RowPitchPx = 0;
        const uint8* Mapped = reinterpret_cast<const uint8*>(BatchReadback->Lock(RowPitchPx));
        if (Mapped && RowPitchPx >= AtlasW) {
          const size_t SrcStride = size_t(RowPitchPx) * size_t(LocalBpp);
          const size_t TileRowBytes = size_t(LocalW) * size_t(LocalBpp);
          const size_t TileBytes = size_t(LocalH) * TileRowBytes;
          for (int32 K = 0; K < LocalM; ++K) {
            const int32 TileX = (K % Cols) * LocalW;
            const int32 TileY = (K / Cols) * LocalH;
            uint8* DstTile = OutBuf + size_t(K) * TileBytes;
            const uint8* SrcTileBase = Mapped + size_t(TileY) * SrcStride + size_t(TileX) * size_t(LocalBpp);
            for (int32 Row = 0; Row < LocalH; ++Row) {
              FMemory::Memcpy(DstTile + size_t(Row) * TileRowBytes, SrcTileBase + size_t(Row) * SrcStride, TileRowBytes);
            }
          }
        }
        BatchReadback->Unlock();
      }
    );
    FlushRenderingCommands();

    const double T3 = FPlatformTime::Seconds();
    Hdr->PoseMs = (T1 - T0) * 1000.0;
    Hdr->RenderSubmitMs = (T_RTDone - T2) * 1000.0;
    Hdr->GpuReadbackMs = (T3 - T_RTDone) * 1000.0;
    Hdr->TotalStepMs = (T3 - T0) * 1000.0;
    return;
  }

  W->SendAllEndOfFrameUpdates();
  {
    TUniquePtr<ISceneRenderBuilder> Builder = ISceneRenderBuilder::Create(W->Scene);
    for (int32 K = 0; K < LocalM; ++K) {
      if (USceneCaptureComponent2D* Cap = BatchCaps[K].Get()) {
        Cap->UpdateSceneCaptureContents(W->Scene, *Builder);
      }
    }
    Builder->Execute();
  }

  const double T2 = FPlatformTime::Seconds();

  TArray<FTextureRenderTargetResource*, TInlineAllocator<128>> RTResources;
  RTResources.Reserve(LocalM);
  for (int32 K = 0; K < LocalM; ++K) {
    RTResources.Add(BatchRTs[K]->GameThread_GetRenderTargetResource());
  }

  const EPixelFormat LocalFmt = BatchRGBD ? PF_FloatRGBA : PF_B8G8R8A8;

  ENQUEUE_RENDER_COMMAND(RLBatchAtlasBlitAndReadback)(
    [this, RTResources = MoveTemp(RTResources), OutBuf, LocalM, LocalW, LocalH, LocalBpp, LocalFmt, Cols, AtlasW, AtlasH](FRHICommandListImmediate& RHICmdList) {
      FTextureRHIRef FirstSrc = (RTResources.Num() > 0 && RTResources[0]) ? RTResources[0]->GetRenderTargetTexture() : FTextureRHIRef();
      if (!FirstSrc.IsValid()) return;
      if (!BatchAtlasTex.IsValid() || BatchAtlasTex->GetSizeX() != uint32(AtlasW) || BatchAtlasTex->GetSizeY() != uint32(AtlasH) || BatchAtlasTex->GetFormat() != LocalFmt) {
        const ETextureCreateFlags ExtraFlags = FirstSrc->GetFlags() & ETextureCreateFlags::SRGB;
        FRHITextureCreateDesc Desc = FRHITextureCreateDesc::Create2D(TEXT("RLBatchAtlas"), AtlasW, AtlasH, LocalFmt)
          .SetFlags(ETextureCreateFlags::ShaderResource | ExtraFlags);
        BatchAtlasTex = RHICmdList.CreateTexture(Desc);
        BatchReadback.Reset();
      }
      if (!BatchReadback.IsValid()) {
        BatchReadback = MakeUnique<FRHIGPUTextureReadback>(TEXT("RLBatchReadback"));
      }

      TArray<FRHITransitionInfo, TInlineAllocator<129>> ToCopy;
      ToCopy.Add(FRHITransitionInfo(BatchAtlasTex, ERHIAccess::Unknown, ERHIAccess::CopyDest));
      for (int32 K = 0; K < LocalM; ++K) {
        if (RTResources[K] && RTResources[K]->GetRenderTargetTexture().IsValid()) {
          ToCopy.Add(FRHITransitionInfo(RTResources[K]->GetRenderTargetTexture(), ERHIAccess::Unknown, ERHIAccess::CopySrc));
        }
      }
      RHICmdList.Transition(ToCopy);

      for (int32 K = 0; K < LocalM; ++K) {
        if (!RTResources[K]) continue;
        FTextureRHIRef Src = RTResources[K]->GetRenderTargetTexture();
        if (!Src.IsValid()) continue;
        FRHICopyTextureInfo CopyInfo;
        CopyInfo.Size = FIntVector(LocalW, LocalH, 1);
        CopyInfo.SourcePosition = FIntVector::ZeroValue;
        CopyInfo.DestPosition = FIntVector((K % Cols) * LocalW, (K / Cols) * LocalH, 0);
        RHICmdList.CopyTexture(Src, BatchAtlasTex, CopyInfo);
      }

      TArray<FRHITransitionInfo, TInlineAllocator<129>> PostCopy;
      PostCopy.Add(FRHITransitionInfo(BatchAtlasTex, ERHIAccess::CopyDest, ERHIAccess::CopySrc));
      for (int32 K = 0; K < LocalM; ++K) {
        if (RTResources[K] && RTResources[K]->GetRenderTargetTexture().IsValid()) {
          PostCopy.Add(FRHITransitionInfo(RTResources[K]->GetRenderTargetTexture(), ERHIAccess::CopySrc, ERHIAccess::SRVMask));
        }
      }
      RHICmdList.Transition(PostCopy);

      BatchReadback->EnqueueCopy(RHICmdList, BatchAtlasTex, FIntVector::ZeroValue, 0, FIntVector(AtlasW, AtlasH, 1));
      RHICmdList.SubmitAndBlockUntilGPUIdle();

      int32 RowPitchPx = 0;
      const uint8* Mapped = reinterpret_cast<const uint8*>(BatchReadback->Lock(RowPitchPx));
      if (Mapped && RowPitchPx >= AtlasW) {
        const size_t SrcStride = size_t(RowPitchPx) * size_t(LocalBpp);
        const size_t TileRowBytes = size_t(LocalW) * size_t(LocalBpp);
        const size_t TileBytes = size_t(LocalH) * TileRowBytes;
        for (int32 K = 0; K < LocalM; ++K) {
          const int32 TileX = (K % Cols) * LocalW;
          const int32 TileY = (K / Cols) * LocalH;
          uint8* DstTile = OutBuf + size_t(K) * TileBytes;
          const uint8* SrcTileBase = Mapped + size_t(TileY) * SrcStride + size_t(TileX) * size_t(LocalBpp);
          for (int32 Row = 0; Row < LocalH; ++Row) {
            FMemory::Memcpy(DstTile + size_t(Row) * TileRowBytes, SrcTileBase + size_t(Row) * SrcStride, TileRowBytes);
          }
        }
      }
      BatchReadback->Unlock();
    }
  );
  FlushRenderingCommands();

  const double T3 = FPlatformTime::Seconds();
  Hdr->PoseMs = (T1 - T0) * 1000.0;
  Hdr->RenderSubmitMs = (T2 - T1) * 1000.0;
  Hdr->GpuReadbackMs = (T3 - T2) * 1000.0;
  Hdr->TotalStepMs = (T3 - T0) * 1000.0;
}

void TickRLBatchLoop(UWorld* W) {
  if (!BatchShmPtr) {
    Finish(TEXT("rl_batch_not_initialized"));
    return;
  }
  auto* Hdr = reinterpret_cast<FRLShmHeader*>(BatchShmPtr);
  while (true) {
    const uint32 Req = Hdr->ReqSeq.load(std::memory_order_acquire);
    if (Req != BatchLastAck) {
      BatchLastActiveTime = FPlatformTime::Seconds();
      const uint32 Cmd = Hdr->Cmd;
      if (Cmd == 3u) {
        BatchLastAck = Req;
        Hdr->AckSeq.store(Req, std::memory_order_release);
        if (W && W->GetGameViewport()) {
          W->GetGameViewport()->bDisableWorldRendering = false;
        }
        Finish();
        return;
      }
      StepRLBatch(W);
      BatchLastAck = Req;
      Hdr->AckSeq.store(Req, std::memory_order_release);
      if (Cmd == 2u) {
        // Return to let UE5 advance 1 world tick (MassTraffic / MassCrowd / Doors) with main viewport disabled
        return;
      }
      continue;
    }
    if (FPlatformTime::Seconds() - BatchLastActiveTime > 90.0) {
      if (W && W->GetGameViewport()) {
        W->GetGameViewport()->bDisableWorldRendering = false;
      }
      Finish(TEXT("rl_batch_idle_timeout"));
      return;
    }
    FPlatformProcess::SleepNoStats(0.00002f);
  }
}
