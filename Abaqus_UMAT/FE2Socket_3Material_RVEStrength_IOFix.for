C=======================================================================
C  FE2Socket_3Material_RVEStrength_IOFix.for
C
C  Material routing:
C    MAT0* : resin (existing UMAT_RESIN; unchanged constitutive logic)
C    MAT1* : carbon-fibre/epoxy input to the shared surrogate
C    MAT2* : para-aramid-fibre/epoxy input to the shared surrogate
C
C  Fibre request payload (16 values):
C    material_id, 6 envelope strains, 9 current/fallback constants
C  I/O fix: deterministic units, read/write response deletion,
C  timeout cancellation; constitutive equations are unchanged.
C
C  Fibre response payload (10 values):
C    9 engineering constants + RVE tensile failure index
C
C  Required fibre material definition:
C    NPROPS >= 10
C      1-9: E1,E2,E3,G12,G13,G23,nu12,nu13,nu23
C      10 : hourglass/shear stabilisation factor
C    NSTATV >= 36
C      SDV1-9   : current homogenised engineering constants
C      SDV10    : UMAT/Python call counter
C      SDV11    : maximum RVE axial tensile failure index
C      SDV12    : viscous fibre-system damage variable
C      SDV13    : active/delete status (1/0)
C      SDV14-19 : local stress components
C      SDV20-25 : local total strain components
C      SDV31-36 : maximum historical local strain envelope
C=======================================================================
      SUBROUTINE UMAT(STRESS,STATEV,DDSDDE,SSE,SPD,SCD,
     1 RPL,DDSDDT,DRPLDE,DRPLDT,
     2 STRAN,DSTRAN,TIME,DTIME,TEMP,DTEMP,PREDEF,DPRED,CMNAME,
     3 NDI,NSHR,NTENS,NSTATV,PROPS,NPROPS,COORDS,DROT,PNEWDT,
     4 CELENT,DFGRD0,DFGRD1,NOEL,NPT,LAYER,KSPT,KSTEP,KINC)
C
      INCLUDE 'ABA_PARAM.INC'
C
      CHARACTER*80 CMNAME
      INTEGER I,J,MAT_ID
C
      DIMENSION STRESS(NTENS),STATEV(NSTATV),
     1 DDSDDE(NTENS,NTENS),DDSDDT(NTENS),DRPLDE(NTENS),
     2 STRAN(NTENS),DSTRAN(NTENS),TIME(2),PREDEF(1),DPRED(1),
     3 PROPS(NPROPS),COORDS(3),DROT(3,3),DFGRD0(3,3),
     4 DFGRD1(3,3)
C
      IF (CMNAME(1:4) .EQ. 'MAT0') THEN
          CALL UMAT_RESIN(STRESS,STATEV,DDSDDE,SSE,SPD,SCD,
     1 RPL,DDSDDT,DRPLDE,DRPLDT,
     2 STRAN,DSTRAN,TIME,DTIME,TEMP,DTEMP,PREDEF,DPRED,CMNAME,
     3 NDI,NSHR,NTENS,NSTATV,PROPS,NPROPS,COORDS,DROT,PNEWDT,
     4 CELENT,DFGRD0,DFGRD1,NOEL,NPT,LAYER,KSPT,KSTEP,KINC)
      ELSE IF (CMNAME(1:4) .EQ. 'MAT1') THEN
          MAT_ID = 1
          CALL UMAT_AI_SHARED(STRESS,STATEV,DDSDDE,SSE,SPD,SCD,
     1 RPL,DDSDDT,DRPLDE,DRPLDT,
     2 STRAN,DSTRAN,TIME,DTIME,TEMP,DTEMP,PREDEF,DPRED,CMNAME,
     3 NDI,NSHR,NTENS,NSTATV,PROPS,NPROPS,COORDS,DROT,PNEWDT,
     4 CELENT,DFGRD0,DFGRD1,NOEL,NPT,LAYER,KSPT,KSTEP,KINC,
     5 MAT_ID)
      ELSE IF (CMNAME(1:4) .EQ. 'MAT2') THEN
          MAT_ID = 2
          CALL UMAT_AI_SHARED(STRESS,STATEV,DDSDDE,SSE,SPD,SCD,
     1 RPL,DDSDDT,DRPLDE,DRPLDT,
     2 STRAN,DSTRAN,TIME,DTIME,TEMP,DTEMP,PREDEF,DPRED,CMNAME,
     3 NDI,NSHR,NTENS,NSTATV,PROPS,NPROPS,COORDS,DROT,PNEWDT,
     4 CELENT,DFGRD0,DFGRD1,NOEL,NPT,LAYER,KSPT,KSTEP,KINC,
     5 MAT_ID)
      ELSE
C         Fail safely if an unexpected user-material name is supplied.
          DO I=1,NTENS
              STRESS(I)=0.0D0
              DO J=1,NTENS
                  DDSDDE(I,J)=0.0D0
              END DO
          END DO
          PNEWDT=0.5D0
      END IF
      RETURN
      END

C=======================================================================
C  Shared-model fibre UMAT for MAT1 (carbon) and MAT2 (para-aramid)
C=======================================================================
      SUBROUTINE UMAT_AI_SHARED(STRESS,STATEV,DDSDDE,SSE,SPD,SCD,
     1 RPL,DDSDDT,DRPLDE,DRPLDT,
     2 STRAN,DSTRAN,TIME,DTIME,TEMP,DTEMP,PREDEF,DPRED,CMNAME,
     3 NDI,NSHR,NTENS,NSTATV,PROPS,NPROPS,COORDS,DROT,PNEWDT,
     4 CELENT,DFGRD0,DFGRD1,NOEL,NPT,LAYER,KSPT,KSTEP,KINC,
     5 MAT_ID)
C
      INCLUDE 'ABA_PARAM.INC'
      CHARACTER*80 CMNAME
C
      DIMENSION STRESS(NTENS),STATEV(NSTATV),
     1 DDSDDE(NTENS,NTENS),DDSDDT(NTENS),DRPLDE(NTENS),
     2 STRAN(NTENS),DSTRAN(NTENS),TIME(2),PREDEF(1),DPRED(1),
     3 PROPS(NPROPS),COORDS(3),DROT(3,3),DFGRD0(3,3),
     4 DFGRD1(3,3)
C
      INTEGER I,J,IOSTAT,MY_UNIT,MAT_ID,CALL_ID
      INTEGER MIN_UPDATE_INC,MAX_RETRIES,RETRY_K,WAIT_LOOP
      INTEGER T_COUNT,COUNT_RATE,COUNT_MAX
      INTEGER START_COUNT,NOW_COUNT,READ_COUNT_RATE,READ_COUNT_MAX
      INTEGER BUSY_WAIT
C
      LOGICAL FILEEXISTS,ENABLE_PYTHON,READ_SUCCESS,WRITE_SUCCESS
C
      DOUBLE PRECISION EPS(6),HG_FACTOR,G_AVG,REAL_STRAN(6)
      DOUBLE PRECISION NU12,NU13,NU23,NU21,NU31,NU32,DELTA
      DOUBLE PRECISION E11,E22,E33,G12,G13,G23,EXT_PARAMS(9)
      DOUBLE PRECISION ALPHA,OLD_VAL,DEL_STAT,FAIL_INDEX
      DOUBLE PRECISION D_FIBER,D_FIBER_OLD,D_FIBER_TARGET
      DOUBLE PRECISION VISC_FIBER,D_RATIO,VISC_PROPS,DAMAGE_RATIO
      DOUBLE PRECISION VAL_CURR,VAL_HIST,ELAPSED
      DOUBLE PRECISION RESPONSE_TIMEOUT_SEC
C
      CHARACTER*1 MAT_CODE
      CHARACTER*256 REQFILE,RESFILE
C
      PARAMETER (ZERO=0.0D0,ONE=1.0D0,TWO=2.0D0)
      PARAMETER (MIN_UPDATE_INC=6)
      PARAMETER (MAX_RETRIES=100)
      PARAMETER (VISC_FIBER=0.005D0)
      PARAMETER (VISC_PROPS=0.005D0)
      PARAMETER (RESPONSE_TIMEOUT_SEC=60.0D0)
C
C     Fibre materials require ten PROPS and at least 36 STATEV entries.
      IF (NPROPS .LT. 10 .OR. NSTATV .LT. 36) THEN
          DO I=1,NTENS
              STRESS(I)=ZERO
              DO J=1,NTENS
                  DDSDDE(I,J)=ZERO
              END DO
          END DO
          PNEWDT=0.5D0
          RETURN
      END IF
C
      IF (MAT_ID .EQ. 1) THEN
          MAT_CODE='C'
      ELSE IF (MAT_ID .EQ. 2) THEN
          MAT_CODE='A'
      ELSE
          MAT_CODE='U'
      END IF
C
C     Current total strain in the local yarn material coordinates.
      DO I=1,NTENS
          REAL_STRAN(I)=STRAN(I)+DSTRAN(I)
      END DO
C
C     Initialise state variables from the material-specific PROPS.
      IF (KSTEP.EQ.1 .AND. KINC.EQ.1 .AND.
     1    STATEV(1).EQ.ZERO) THEN
          DO I=1,9
              STATEV(I)=PROPS(I)
          END DO
          STATEV(10)=ZERO
          STATEV(11)=ZERO
          STATEV(12)=ZERO
          STATEV(13)=ONE
          DO I=1,12
              STATEV(13+I)=ZERO
          END DO
          DO I=1,6
              STATEV(30+I)=ZERO
          END DO
      END IF
C
C     Deleted integration points remain inactive.
      DEL_STAT=STATEV(13)
      IF (DEL_STAT .LT. 0.5D0) THEN
          DO I=1,NTENS
              STRESS(I)=ZERO
              DO J=1,NTENS
                  DDSDDE(I,J)=ZERO
              END DO
          END DO
          RETURN
      END IF
C
      STATEV(10)=STATEV(10)+ONE
      CALL_ID=INT(STATEV(10))
C
C     Maximum historical strain envelope supplied to the surrogate.
      DO I=1,NTENS
          VAL_CURR=REAL_STRAN(I)
          VAL_HIST=STATEV(30+I)
          IF (ABS(VAL_CURR) .GT. ABS(VAL_HIST)) THEN
              STATEV(30+I)=VAL_CURR
          END IF
      END DO
C
C     Use initial PBC constants during the first few UMAT calls.
      IF (KSTEP.EQ.1 .AND. STATEV(10).LT.MIN_UPDATE_INC .AND.
     1    KINC.LE.MIN_UPDATE_INC) THEN
          DO I=1,9
              STATEV(I)=PROPS(I)
          END DO
          ENABLE_PYTHON=.FALSE.
      ELSE
          ENABLE_PYTHON=.TRUE.
      END IF
C
      IF (ENABLE_PYTHON) THEN
          DO I=1,NTENS
              EPS(I)=STATEV(30+I)
          END DO
C
          CALL SYSTEM_CLOCK(T_COUNT,COUNT_RATE,COUNT_MAX)
C
          WRITE(REQFILE,100) MAT_CODE,KSTEP,KINC,NOEL,NPT,
     1         CALL_ID,T_COUNT
 100      FORMAT('R:\UMAT_Data\Requests\req_',A1,'_',I6.6,'_',
     1     I8.8,'_',I8.8,'_',I2.2,'_',I8.8,'_',I10.10,'.txt')
C
          WRITE(RESFILE,110) MAT_CODE,KSTEP,KINC,NOEL,NPT,
     1         CALL_ID,T_COUNT
 110      FORMAT('R:\UMAT_Data\Responses\res_',A1,'_',I6.6,'_',
     1     I8.8,'_',I8.8,'_',I2.2,'_',I8.8,'_',I10.10,'.txt')
C
C         Use the same deterministic file unit strategy as the verified
C         two-material implementation.  NEWUNIT caused intermittent unit
C         collisions in the threaded 3-D run, leaving zero-byte requests.
          MY_UNIT=50000000+NOEL+NPT*100000
          IF (MY_UNIT .GT. 99999999) THEN
              MY_UNIT=50000000+MOD(NOEL,100000)
     1               +MOD(NPT,100)*100000
          END IF
C
C         Payload: material ID + six strains + nine fallback constants.
C         STATUS='REPLACE' guarantees that a retry cannot retain stale data.
          WRITE_SUCCESS=.FALSE.
          RETRY_K=0
          DO WHILE (RETRY_K.LT.MAX_RETRIES .AND.
     1              .NOT.WRITE_SUCCESS)
              RETRY_K=RETRY_K+1
              OPEN(UNIT=MY_UNIT,FILE=TRIM(REQFILE),
     1             STATUS='REPLACE',ACTION='WRITE',IOSTAT=IOSTAT)
              IF (IOSTAT .EQ. 0) THEN
                  WRITE(MY_UNIT,200,IOSTAT=IOSTAT) MAT_ID,
     1                 EPS(1),EPS(2),EPS(3),EPS(4),EPS(5),EPS(6),
     2                 (STATEV(I),I=1,9)
 200              FORMAT(I2,1X,15(E23.15,1X))
                  IF (IOSTAT .EQ. 0) THEN
                      CLOSE(MY_UNIT,STATUS='KEEP',IOSTAT=IOSTAT)
                      IF (IOSTAT .EQ. 0) WRITE_SUCCESS=.TRUE.
                  ELSE
                      CLOSE(MY_UNIT,STATUS='DELETE')
                  END IF
              END IF
              IF (.NOT.WRITE_SUCCESS) THEN
                  DO WAIT_LOOP=1,5000
                      CONTINUE
                  END DO
              END IF
          END DO
C
C         Wall-clock bounded wait.  ACTION='READWRITE' is intentional:
C         on Windows it gives CLOSE(STATUS='DELETE') permission to remove
C         the response.  ACTION='READ' was the reason response files
C         accumulated in the 3-D run.
          IF (WRITE_SUCCESS) THEN
              READ_SUCCESS=.FALSE.
              CALL SYSTEM_CLOCK(START_COUNT,READ_COUNT_RATE,
     1                          READ_COUNT_MAX)
              DO WHILE (.NOT.READ_SUCCESS)
                  INQUIRE(FILE=TRIM(RESFILE),EXIST=FILEEXISTS)
                  IF (FILEEXISTS) THEN
                      OPEN(UNIT=MY_UNIT,FILE=TRIM(RESFILE),
     1                     STATUS='OLD',ACTION='READWRITE',
     2                     IOSTAT=IOSTAT)
                      IF (IOSTAT .EQ. 0) THEN
                          READ(MY_UNIT,*,IOSTAT=IOSTAT)
     1                         (EXT_PARAMS(I),I=1,9),FAIL_INDEX
                          IF (IOSTAT .EQ. 0) THEN
                              CLOSE(MY_UNIT,STATUS='DELETE',
     1                              IOSTAT=IOSTAT)
C                             A parsed response is consumed once.  If its
C                             constants are invalid, retain the old PBC/AI
C                             constants instead of waiting for a file that
C                             has already been deleted.
                              READ_SUCCESS=.TRUE.
                              IF (EXT_PARAMS(1).GT.ONE .AND.
     1                            EXT_PARAMS(2).GT.ONE .AND.
     2                            EXT_PARAMS(3).GT.ONE .AND.
     3                            EXT_PARAMS(4).GT.ZERO .AND.
     4                            EXT_PARAMS(5).GT.ZERO .AND.
     5                            EXT_PARAMS(6).GT.ZERO .AND.
     6                            FAIL_INDEX.GE.ZERO) THEN
                                  ALPHA=DTIME/(VISC_PROPS+DTIME)
                                  DO I=1,9
                                      OLD_VAL=STATEV(I)
                                      STATEV(I)=(ONE-ALPHA)*OLD_VAL
     1                                         +ALPHA*EXT_PARAMS(I)
                                  END DO
                                  IF (FAIL_INDEX.GT.STATEV(11))
     1                                STATEV(11)=FAIL_INDEX
                              END IF
                          ELSE
                              CLOSE(MY_UNIT,STATUS='DELETE',
     1                              IOSTAT=IOSTAT)
                              READ_SUCCESS=.TRUE.
                          END IF
                      END IF
                  END IF
C
                  IF (.NOT.READ_SUCCESS) THEN
                      CALL SYSTEM_CLOCK(NOW_COUNT,COUNT_RATE,
     1                                  COUNT_MAX)
                      ELAPSED=ZERO
                      IF (READ_COUNT_RATE .GT. 0) THEN
                          IF (NOW_COUNT .GE. START_COUNT) THEN
                              ELAPSED=DBLE(NOW_COUNT-START_COUNT)
     1                                /DBLE(READ_COUNT_RATE)
                          ELSE
                              ELAPSED=DBLE(READ_COUNT_MAX-START_COUNT
     1                                +NOW_COUNT+1)
     2                                /DBLE(READ_COUNT_RATE)
                          END IF
                      END IF
                      IF (ELAPSED .GE. RESPONSE_TIMEOUT_SEC) EXIT
                      DO BUSY_WAIT=1,500
                          CONTINUE
                      END DO
                  END IF
              END DO
C
C             Cancel an unserved request at timeout.  The Python server
C             checks that the request still exists before publishing a
C             response, preventing late orphan responses.
              IF (.NOT.READ_SUCCESS) THEN
                  INQUIRE(FILE=TRIM(REQFILE),EXIST=FILEEXISTS)
                  IF (FILEEXISTS) THEN
                      OPEN(UNIT=MY_UNIT,FILE=TRIM(REQFILE),
     1                     STATUS='OLD',ACTION='READWRITE',
     2                     IOSTAT=IOSTAT)
                      IF (IOSTAT .EQ. 0)
     1                    CLOSE(MY_UNIT,STATUS='DELETE',IOSTAT=IOSTAT)
                  END IF
                  INQUIRE(FILE=TRIM(RESFILE),EXIST=FILEEXISTS)
                  IF (FILEEXISTS) THEN
                      OPEN(UNIT=MY_UNIT,FILE=TRIM(RESFILE),
     1                     STATUS='OLD',ACTION='READWRITE',
     2                     IOSTAT=IOSTAT)
                      IF (IOSTAT .EQ. 0)
     1                    CLOSE(MY_UNIT,STATUS='DELETE',IOSTAT=IOSTAT)
                  END IF
              END IF
          END IF
      END IF
C
C     Material-specific RVE strength index is returned by Python.
C     STATEV(11): maximum tensile failure index from the RVE data.
C     STATEV(12): viscously regularised fibre-system damage variable.
      D_FIBER_OLD=STATEV(12)
      IF (STATEV(11) .GE. ONE) THEN
          D_FIBER_TARGET=0.99D0
      ELSE
          D_FIBER_TARGET=D_FIBER_OLD
      END IF
      IF (D_FIBER_TARGET .LT. D_FIBER_OLD)
     1    D_FIBER_TARGET=D_FIBER_OLD
C
      D_RATIO=DTIME/(VISC_FIBER+DTIME)
      D_FIBER=D_RATIO*D_FIBER_TARGET
     1       +(ONE-D_RATIO)*D_FIBER_OLD
      STATEV(12)=D_FIBER
C
C     Build the orthotropic tangent from nine engineering constants.
      E11=STATEV(1)
      E22=STATEV(2)
      E33=STATEV(3)
      G12=STATEV(4)
      G13=STATEV(5)
      G23=STATEV(6)
      NU12=STATEV(7)
      NU13=STATEV(8)
      NU23=STATEV(9)
      HG_FACTOR=PROPS(10)
C
      NU21=(E22/E11)*NU12
      NU31=(E33/E11)*NU13
      NU32=(E33/E22)*NU23
      DELTA=ONE-NU12*NU21-NU23*NU32-NU31*NU13
     1      -TWO*NU12*NU23*NU31
      IF (ABS(DELTA) .LT. 1.0D-12) DELTA=1.0D-9
C
      DO I=1,NTENS
          DO J=1,NTENS
              DDSDDE(I,J)=ZERO
          END DO
      END DO
C
      DDSDDE(1,1)=E11*(ONE-NU23*NU32)/DELTA
      DDSDDE(1,2)=E11*(NU21+NU31*NU23)/DELTA
      DDSDDE(1,3)=E11*(NU31+NU21*NU32)/DELTA
      DDSDDE(2,2)=E22*(ONE-NU13*NU31)/DELTA
      DDSDDE(2,3)=E22*(NU32+NU12*NU31)/DELTA
      DDSDDE(3,3)=E33*(ONE-NU12*NU21)/DELTA
      DDSDDE(4,4)=G12
      DDSDDE(5,5)=G13
      DDSDDE(6,6)=G23
C
      DO I=1,3
          DO J=I+1,3
              DDSDDE(J,I)=DDSDDE(I,J)
          END DO
      END DO
C
      G_AVG=(G12+G13+G23)/3.0D0
      DO I=4,NTENS
          DDSDDE(I,I)=DDSDDE(I,I)+HG_FACTOR*G_AVG
      END DO
C
      DO I=1,NTENS
          DO J=1,NTENS
              DDSDDE(I,J)=DDSDDE(I,J)*(ONE-D_FIBER)
          END DO
      END DO
C
C     Apply newly accumulated damage once to the previously stored stress.
C     The order below avoids multiplying the new stress increment twice.
      DAMAGE_RATIO=(ONE-D_FIBER)/(ONE-D_FIBER_OLD+1.0D-10)
      IF (DAMAGE_RATIO .GT. ONE) DAMAGE_RATIO=ONE
      IF (DAMAGE_RATIO .LT. ZERO) DAMAGE_RATIO=ZERO
      DO I=1,NTENS
          STRESS(I)=STRESS(I)*DAMAGE_RATIO
      END DO
C
C     Add the current increment using the already degraded tangent.
      DO I=1,NTENS
          DO J=1,NTENS
              STRESS(I)=STRESS(I)+DDSDDE(I,J)*DSTRAN(J)
          END DO
      END DO
C
      IF (D_FIBER .GT. 0.95D0) THEN
          STATEV(13)=ZERO
          DO I=1,NTENS
              STRESS(I)=ZERO
              DO J=1,NTENS
                  DDSDDE(I,J)=ZERO
              END DO
          END DO
      ELSE
          STATEV(13)=ONE
      END IF
C
      DO I=1,NTENS
          STATEV(13+I)=STRESS(I)
          STATEV(19+I)=REAL_STRAN(I)
      END DO
C
      RETURN
      END

C=======================================================================
C  Resin UMAT copied from the supplied code.  Constitutive logic unchanged.
C=======================================================================
      SUBROUTINE UMAT_RESIN(STRESS,STATEV,DDSDDE,SSE,SPD,SCD,
     1 RPL,DDSDDT,DRPLDE,DRPLDT,
     2 STRAN,DSTRAN,TIME,DTIME,TEMP,DTEMP,PREDEF,DPRED,CMNAME,
     3 NDI,NSHR,NTENS,NSTATV,PROPS,NPROPS,COORDS,DROT,PNEWDT,
     4 CELENT,DFGRD0,DFGRD1,NOEL,NPT,LAYER,KSPT,KSTEP,KINC)
C
      INCLUDE 'ABA_PARAM.INC'
      CHARACTER*80 CMNAME
C
      DIMENSION STRESS(NTENS),STATEV(NSTATV),
     1 DDSDDE(NTENS,NTENS),DDSDDT(NTENS),DRPLDE(NTENS),
     2 STRAN(NTENS),DSTRAN(NTENS),TIME(2),PREDEF(1),DPRED(1),
     3 PROPS(NPROPS),COORDS(3),DROT(3,3),DFGRD0(3,3),
     4 DFGRD1(3,3)
      DIMENSION PSTRESS(NTENS)
C
      DOUBLE PRECISION E,V,SYIELD0,H,TM,CM,GAMMA_M,ALPHA_M
      DOUBLE PRECISION VISC_COEFF
      DOUBLE PRECISION EI,DM,DEL_STAT,G,LAMDA,STRESSM,SEQ
      DOUBLE PRECISION DEI,DLAMDA,SYIELD,DM_TARGET,DM_OLD
      DOUBLE PRECISION I1,SVM,KM,REAL_STRAN(6),DM_CALC
      INTEGER I,J
C
C     Read the original resin material parameters.
      E=PROPS(1)
      V=PROPS(2)
      SYIELD0=PROPS(3)
      H=PROPS(4)
      TM=PROPS(5)
      CM=PROPS(6)
      GAMMA_M=PROPS(7)
      ALPHA_M=PROPS(8)
      VISC_COEFF=0.005D0
      IF (NPROPS .GE. 9) VISC_COEFF=PROPS(9)
C
      EI=STATEV(11)
      DM=STATEV(12)
      DM_OLD=DM
      DEL_STAT=STATEV(13)
C
      DO I=1,NTENS
          REAL_STRAN(I)=STRAN(I)+DSTRAN(I)
      END DO
C
      IF (KSTEP.EQ.1 .AND. KINC.EQ.1 .AND.
     1    STATEV(13).EQ.0.0D0) THEN
          IF (ABS(STRESS(1)) .LT. 1.0D-5) THEN
              EI=0.0D0
              DM=0.0D0
              DEL_STAT=1.0D0
              STATEV(11)=EI
              STATEV(12)=DM
              STATEV(13)=DEL_STAT
          END IF
      END IF
C
      IF (DEL_STAT .LT. 0.5D0) THEN
          DO I=1,NTENS
              STRESS(I)=0.0D0
              DO J=1,NTENS
                  DDSDDE(I,J)=0.0D0
              END DO
          END DO
          RETURN
      END IF
C
C     Elastic predictor.
      G=E/(2.0D0*(1.0D0+V))
      LAMDA=E*V/((1.0D0+V)*(1.0D0-2.0D0*V))
C
      DO I=1,NTENS
          DO J=1,NTENS
              DDSDDE(I,J)=0.0D0
          END DO
      END DO
      DO I=1,NDI
          DO J=1,NDI
              DDSDDE(I,J)=LAMDA
          END DO
          DDSDDE(I,I)=LAMDA+2.0D0*G
      END DO
      DO I=NDI+1,NTENS
          DDSDDE(I,I)=G
      END DO
C
      DO I=1,NTENS
          DO J=1,NTENS
              STRESS(I)=STRESS(I)+DDSDDE(I,J)*DSTRAN(J)
          END DO
      END DO
C
      STRESSM=(STRESS(1)+STRESS(2)+STRESS(3))/3.0D0
      DO I=1,3
          PSTRESS(I)=STRESS(I)-STRESSM
      END DO
      DO I=4,NTENS
          PSTRESS(I)=STRESS(I)
      END DO
C
      SEQ=SQRT(1.5D0*(PSTRESS(1)**2+PSTRESS(2)**2
     1   +PSTRESS(3)**2+2.0D0*(PSTRESS(4)**2
     2   +PSTRESS(5)**2+PSTRESS(6)**2)))
C
      SYIELD=SYIELD0+H*EI
      IF (SEQ-SYIELD .GT. 1.0D-5) THEN
          DEI=(SEQ-SYIELD)/(H+3.0D0*G)
          EI=EI+DEI
          DLAMDA=3.0D0*DEI/(2.0D0*SEQ)
          DO I=1,3
              STRESS(I)=STRESS(I)
     1                 -2.0D0*G*PSTRESS(I)*DLAMDA
          END DO
          DO I=4,NTENS
              STRESS(I)=STRESS(I)-G*PSTRESS(I)*DLAMDA
          END DO
      END IF
C
C     Original Raghava-type damage evolution.
      I1=STRESS(1)+STRESS(2)+STRESS(3)
      SVM=SQRT(0.5D0*((STRESS(1)-STRESS(2))**2
     1   +(STRESS(2)-STRESS(3))**2
     2   +(STRESS(1)-STRESS(3))**2
     3   +6.0D0*(STRESS(4)**2+STRESS(5)**2+STRESS(6)**2)))
C
      IF (TM*CM .GT. 1.0D-5) THEN
          KM=(SQRT(4.0D0*TM*CM*SVM**2
     1      +(CM-TM)**2*I1**2)+(CM-TM)*I1)/(2.0D0*TM*CM)
      ELSE
          KM=0.0D0
      END IF
C
      DM_TARGET=DM_OLD
      IF (KM .GT. 1.0D0) THEN
          DM_CALC=1.0D0-EXP(GAMMA_M*(1.0D0-KM))
          IF (DM_CALC .GT. 0.99D0) DM_CALC=0.99D0
          DM_TARGET=MAX(DM_OLD,DM_CALC)
      END IF
C
      IF (VISC_COEFF .GT. 1.0D-8) THEN
          DM=(DTIME/(VISC_COEFF+DTIME))*DM_TARGET
     1      +(VISC_COEFF/(VISC_COEFF+DTIME))*DM_OLD
      ELSE
          DM=DM_TARGET
      END IF
C
      DO I=1,NTENS
          STRESS(I)=STRESS(I)*(1.0D0-DM)
          DO J=1,NTENS
              DDSDDE(I,J)=DDSDDE(I,J)*(1.0D0-DM)
          END DO
      END DO
C
      IF (DM .GT. 0.98D0) THEN
          STATEV(13)=0.0D0
          DO I=1,NTENS
              STRESS(I)=0.0D0
          END DO
      ELSE
          STATEV(13)=1.0D0
      END IF
C
      STATEV(11)=EI
      STATEV(12)=DM
      DO I=1,NTENS
          STATEV(13+I)=STRESS(I)
          STATEV(19+I)=REAL_STRAN(I)
      END DO
C
      RETURN
      END
